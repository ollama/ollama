//go:build windows || darwin

package ui

import (
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/url"
	"regexp"
	"slices"
	"strconv"
	"strings"

	"github.com/ollama/ollama/internal/modelref"
	"github.com/ollama/ollama/types/model"
	"golang.org/x/net/html"
)

// The public directory and a signed-in user's Cloud models are independent.
// Only request the public search and tags pages. Never send the desktop session,
// local inventory, or an account signature to these endpoints.
type catalogItem struct {
	Name        string   `json:"name"`
	Description string   `json:"description"`
	Features    []string `json:"features"`
	Sizes       []string `json:"sizes"`
	Downloads   string   `json:"downloads,omitempty"`
	Context     string   `json:"context,omitempty"`
}

type catalogPage struct {
	Models []catalogItem `json:"models"`
	More   bool          `json:"more"`
}

type catalogVariant struct {
	Name    string `json:"name"`
	Size    string `json:"size"`
	Context string `json:"context,omitempty"`
	Input   string `json:"input,omitempty"`
	Cloud   bool   `json:"cloud"`
}

func publicModelName(raw string) bool {
	return strings.Count(raw, "/") <= 1 && model.ParseName(raw).IsValid()
}

func (s *Server) catalogDocument(r *http.Request, path string, fragment bool) (*html.Node, error) {
	req, err := http.NewRequestWithContext(r.Context(), http.MethodGet, strings.TrimRight(OllamaDotCom, "/")+path, nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("Accept", "text/html")
	if fragment {
		req.Header.Set("HX-Request", "true")
	}
	client := s.httpClient()
	client.CheckRedirect = func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }
	resp, err := client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, errors.New(resp.Status)
	}
	body := &io.LimitedReader{R: resp.Body, N: 8 << 20}
	doc, err := html.Parse(body)
	if body.N == 0 {
		return nil, errors.New("catalog page too large")
	}
	return doc, err
}

func (s *Server) searchCatalog(w http.ResponseWriter, r *http.Request) error {
	in := r.URL.Query()
	out := url.Values{}
	term := strings.TrimSpace(in.Get("q"))
	if len(term) > 512 {
		return desktopError(w, 400, "Search is too long.")
	}
	if term != "" {
		out.Set("q", term)
	}
	for key, allowed := range map[string][]string{
		"c": {"local", "cloud", "tools", "thinking", "vision", "audio", "embedding", "decision"},
		"s": {"8", "16", "32", "64", "over64"},
		"o": {"popular", "newest", "name", "price", "context"},
	} {
		for _, value := range in[key] {
			if value == "" {
				continue
			}
			if !slices.Contains(allowed, value) {
				return desktopError(w, 400, "Invalid search filter.")
			}
			if !slices.Contains(out[key], value) {
				out.Add(key, value)
			}
		}
	}
	page := 1
	if raw := in.Get("page"); raw != "" {
		var err error
		page, err = strconv.Atoi(raw)
		if err != nil || page < 1 || page > 10000 {
			return desktopError(w, 400, "Invalid page.")
		}
		if page > 1 {
			out.Set("page", raw)
		}
	}
	path := "/search"
	if len(out) > 0 {
		path += "?" + out.Encode()
	}
	doc, err := s.catalogDocument(r, path, page > 1)
	if err != nil {
		return desktopError(w, 502, "Couldn’t reach the Ollama catalog. Check your connection and try again.")
	}
	results, ok := readCatalog(doc)
	if !ok {
		return desktopError(w, 502, "Couldn’t read these results. Try again or open ollama.com.")
	}
	w.Header().Set("Content-Type", "application/json")
	return json.NewEncoder(w).Encode(results)
}

func (s *Server) modelVariants(w http.ResponseWriter, r *http.Request) error {
	raw := r.URL.Query().Get("model")
	if !publicModelName(raw) || strings.Contains(raw, ":") {
		return desktopError(w, 400, "Invalid model family.")
	}
	name := model.ParseName(raw)
	doc, err := s.catalogDocument(r, "/"+name.DisplayNamespaceModel()+"/tags", false)
	if err != nil {
		return desktopError(w, 502, "Couldn’t reach the model page. Check your connection and try again.")
	}
	variants := readVariants(doc, name)
	if len(variants) == 0 {
		return desktopError(w, 502, "Couldn’t find any variants here. Check this model on ollama.com.")
	}
	w.Header().Set("Content-Type", "application/json")
	return json.NewEncoder(w).Encode(variants)
}

func catalogAttr(n *html.Node, key string) string {
	for _, a := range n.Attr {
		if a.Key == key {
			return a.Val
		}
	}
	return ""
}

// Reduce the directory to plain text and validated model identifiers. HTML,
// scripts and links from it never enter the webview.
func catalogText(n *html.Node) string {
	var b strings.Builder
	for d := range n.Descendants() {
		if d.Type == html.TextNode && d.Parent.Data != "script" && d.Parent.Data != "style" {
			b.WriteString(d.Data)
			b.WriteByte(' ')
		}
	}
	return strings.Join(strings.Fields(b.String()), " ")
}

func catalogLink(n *html.Node) (string, bool) {
	if n.Type != html.ElementNode || n.Data != "a" {
		return "", false
	}
	href := catalogAttr(n, "href")
	if !strings.HasPrefix(href, "/") || strings.Count(href, "/") != 2 {
		return "", false
	}
	raw := strings.TrimPrefix(href, "/")
	if !publicModelName(raw) {
		return "", false
	}
	return strings.TrimPrefix(raw, "library/"), true
}

var parameterCount = regexp.MustCompile(`^[eE]?[0-9][0-9.]*(?:[xX][0-9.]+)?[bm]$`)

func readCatalog(doc *html.Node) (catalogPage, bool) {
	page := catalogPage{Models: []catalogItem{}}
	seen := map[string]bool{}
	empty := false
	for n := range doc.Descendants() {
		if n.Type == html.TextNode && strings.Contains(strings.ToLower(n.Data), "no models found") {
			empty = true
		}
		if n.Type != html.ElementNode {
			continue
		}
		if strings.HasPrefix(catalogAttr(n, "hx-get"), "/search?page=") {
			page.More = true
		}
		raw, ok := catalogLink(n)
		if !ok || strings.Contains(raw, ":") || seen[raw] {
			continue
		}
		item := catalogItem{Name: raw, Features: []string{}, Sizes: []string{}}
		heading := false
		for d := range n.Descendants() {
			if d.Type != html.ElementNode {
				continue
			}
			switch d.Data {
			case "h2":
				heading = true
			case "p":
				item.Description = catalogText(d)
			case "span":
				title := strings.ToLower(catalogAttr(d, "title"))
				value := catalogText(d)
				switch {
				case strings.HasSuffix(title, " downloads"):
					item.Downloads = value
				case title == "context window":
					item.Context = value
				default:
					feature := strings.ToLower(value)
					switch feature {
					case "tools", "thinking", "vision", "audio", "speech", "embedding", "cloud", "decision", "image generation":
						if !slices.Contains(item.Features, feature) {
							item.Features = append(item.Features, feature)
						}
					default:
						if title == "" && parameterCount.MatchString(value) && !slices.Contains(item.Sizes, value) {
							item.Sizes = append(item.Sizes, value)
						}
					}
				}
			}
		}
		if heading {
			page.Models = append(page.Models, item)
			seen[raw] = true
		}
	}
	return page, len(page.Models) > 0 || empty
}

func readVariants(doc *html.Node, family model.Name) []catalogVariant {
	var variants []catalogVariant
	seen := map[string]bool{}
	for a := range doc.Descendants() {
		raw, ok := catalogLink(a)
		if !ok || !strings.Contains(raw, ":") || seen[raw] {
			continue
		}
		name := model.ParseName(raw)
		if !strings.EqualFold(name.DisplayNamespaceModel(), family.DisplayNamespaceModel()) {
			continue
		}
		// Each tag has a compact link with the metadata and a second link
		// containing just its name. Prefer the one with size/usage information.
		parts := strings.Split(catalogText(a), "•")
		if len(parts) < 2 {
			continue
		}
		size := strings.TrimSpace(parts[1])
		if size == "" {
			continue
		}
		variant := catalogVariant{Name: raw, Size: size, Cloud: modelref.HasExplicitCloudSource(raw) || strings.Contains(strings.ToLower(size), "usage")}
		for _, part := range parts[2:] {
			value := strings.TrimSpace(part)
			if strings.HasSuffix(value, " context window") {
				variant.Context = strings.TrimSuffix(value, " context window")
			}
			if strings.HasSuffix(value, " input") && variant.Input == "" {
				variant.Input = strings.TrimSuffix(value, " input")
			}
		}
		variants = append(variants, variant)
		seen[raw] = true
	}
	return variants
}
