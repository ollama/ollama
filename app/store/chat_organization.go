//go:build windows || darwin

package store

import (
	"database/sql"
	"errors"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/mattn/go-sqlite3"
	"golang.org/x/text/cases"
	"golang.org/x/text/unicode/norm"
)

type ChatCategory struct {
	ID   int64  `json:"id"`
	Name string `json:"name"`
}

type ChatAssignment struct {
	CategoryID int64  `json:"categoryId"`
	Status     string `json:"status"`
}

type HistoryView struct {
	Width   int    `json:"width"`
	GroupBy string `json:"groupBy"`
}

type ChatHistory struct {
	HistoryView
	Categories  []ChatCategory            `json:"categories"`
	Assignments map[string]ChatAssignment `json:"assignments"`
}

var (
	ErrInvalidHistory = errors.New("invalid history settings")
	ErrCategoryExists = errors.New("category already exists")
)

func (s *Store) ChatHistory() (ChatHistory, error) {
	out := ChatHistory{Categories: []ChatCategory{}, Assignments: make(map[string]ChatAssignment)}
	if err := s.ensureDB(); err != nil {
		return out, err
	}
	db := s.db.conn
	if err := db.QueryRow(`SELECT sidebar_width, group_by FROM desktop_history_view WHERE id = 1`).Scan(&out.Width, &out.GroupBy); err != nil {
		return out, err
	}
	categories, err := db.Query(`SELECT id, name FROM desktop_categories ORDER BY name_key`)
	if err != nil {
		return out, err
	}
	defer categories.Close()
	for categories.Next() {
		var c ChatCategory
		if err := categories.Scan(&c.ID, &c.Name); err != nil {
			return out, err
		}
		out.Categories = append(out.Categories, c)
	}
	if err := categories.Err(); err != nil {
		return out, err
	}
	rows, err := db.Query(`SELECT chat_id, COALESCE(category_id,0), status FROM desktop_chat_organization
		WHERE category_id IS NOT NULL OR status <> ''`)
	if err != nil {
		return out, err
	}
	defer rows.Close()
	for rows.Next() {
		var id string
		var a ChatAssignment
		if err := rows.Scan(&id, &a.CategoryID, &a.Status); err != nil {
			return out, err
		}
		out.Assignments[id] = a
	}
	return out, rows.Err()
}

// Changing the width and changing the grouping are independent operations.
func (s *Store) UpdateHistoryView(view HistoryView) error {
	if view.Width == 0 && view.GroupBy == "" || view.Width != 0 && (view.Width < 220 || view.Width > 480) {
		return ErrInvalidHistory
	}
	switch view.GroupBy {
	case "", "recent", "category", "status", "title":
	default:
		return ErrInvalidHistory
	}
	if err := s.ensureDB(); err != nil {
		return err
	}
	_, err := s.db.conn.Exec(`UPDATE desktop_history_view SET
		sidebar_width = COALESCE(NULLIF(?,0),sidebar_width),
		group_by = COALESCE(NULLIF(?,''),group_by) WHERE id = 1`, view.Width, view.GroupBy)
	return err
}

func validHistoryText(text string, limit int) bool {
	return text != "" && utf8.RuneCountInString(text) <= limit && strings.IndexFunc(text, unicode.IsControl) < 0
}

func saveCategory(tx *sql.Tx, id int64, name string) (int64, error) {
	name = norm.NFC.String(strings.TrimSpace(name))
	if !validHistoryText(name, 64) || id < 0 {
		return 0, ErrInvalidHistory
	}
	key := cases.Fold().String(name)
	var result sql.Result
	var err error
	if id == 0 {
		result, err = tx.Exec(`INSERT INTO desktop_categories(name, name_key) VALUES (?,?)`, name, key)
	} else {
		result, err = tx.Exec(`UPDATE desktop_categories SET name = ?, name_key = ? WHERE id = ?`, name, key, id)
	}
	if err != nil {
		var se sqlite3.Error
		if errors.As(err, &se) && se.ExtendedCode == sqlite3.ErrConstraintUnique {
			return 0, ErrCategoryExists
		}
		return 0, err
	}
	if id == 0 {
		return result.LastInsertId()
	}
	return id, requireHistoryRow(result, nil)
}

func requireHistoryRow(result sql.Result, err error) error {
	if err != nil {
		return err
	}
	n, err := result.RowsAffected()
	if err == nil && n == 0 {
		return sql.ErrNoRows
	}
	return err
}

func (s *Store) SaveChatCategory(id int64, name string) error {
	if err := s.ensureDB(); err != nil {
		return err
	}
	tx, err := s.db.conn.Begin()
	if err != nil {
		return err
	}
	defer tx.Rollback()
	if _, err := saveCategory(tx, id, name); err != nil {
		return err
	}
	return tx.Commit()
}

func (s *Store) DeleteChatCategory(id int64) error {
	if err := s.ensureDB(); err != nil {
		return err
	}
	return requireHistoryRow(s.db.conn.Exec(`DELETE FROM desktop_categories WHERE id = ?`, id))
}

func updateChatTitle(db interface {
	Exec(string, ...any) (sql.Result, error)
}, id, raw string,
) error {
	title := strings.TrimSpace(raw)
	if !validHistoryText(title, 256) {
		return ErrInvalidHistory
	}
	return requireHistoryRow(db.Exec(`UPDATE chats SET title = ? WHERE id = ?`, title, id))
}

type ChatEdit struct {
	ChatAssignment
	Title       *string `json:"title,omitempty"`
	NewCategory *string `json:"newCategory,omitempty"`
}

// Keep a title change, optional category creation and assignment atomic.
// Never round-trip the messages, which may be growing during a reply.
func (s *Store) OrganizeChat(chatID string, edit ChatEdit) error {
	switch edit.Status {
	case "", "todo", "active", "waiting", "done":
	default:
		return ErrInvalidHistory
	}
	if edit.CategoryID < 0 || (edit.NewCategory != nil && edit.CategoryID != 0) {
		return ErrInvalidHistory
	}
	if err := s.ensureDB(); err != nil {
		return err
	}
	tx, err := s.db.conn.Begin()
	if err != nil {
		return err
	}
	defer tx.Rollback()
	if edit.Title != nil {
		err = updateChatTitle(tx, chatID, *edit.Title)
	} else {
		var exists int
		err = tx.QueryRow(`SELECT 1 FROM chats WHERE id = ?`, chatID).Scan(&exists)
	}
	if err != nil {
		return err
	}
	if edit.NewCategory != nil {
		edit.CategoryID, err = saveCategory(tx, 0, *edit.NewCategory)
	} else if edit.CategoryID != 0 {
		var exists int
		err = tx.QueryRow(`SELECT 1 FROM desktop_categories WHERE id = ?`, edit.CategoryID).Scan(&exists)
	}
	if err != nil {
		return err
	}
	if edit.CategoryID == 0 && edit.Status == "" {
		_, err = tx.Exec(`DELETE FROM desktop_chat_organization WHERE chat_id = ?`, chatID)
	} else {
		_, err = tx.Exec(`INSERT INTO desktop_chat_organization(chat_id, category_id, status)
			VALUES (?,NULLIF(?,0),?) ON CONFLICT(chat_id) DO UPDATE SET
			category_id=excluded.category_id, status=excluded.status`, chatID, edit.CategoryID, edit.Status)
	}
	if err != nil {
		return err
	}
	return tx.Commit()
}
