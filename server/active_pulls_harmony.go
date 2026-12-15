//go:build harmonyos

package server

import (
	"context"
	"errors"
	"net/http"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/types/model"
)

type harmonyCoreDigestProgress struct {
	Total     int64 `json:"total"`
	Completed int64 `json:"completed"`
}

type harmonyCoreDownload struct {
	Model     string                               `json:"model"`
	Status    string                               `json:"status"`
	Digests   map[string]harmonyCoreDigestProgress `json:"digests"`
	CreatedAt time.Time                            `json:"created_at"`
	UpdatedAt time.Time                            `json:"updated_at"`
	Error     string                               `json:"error,omitempty"`
}

type harmonyCorePullTracker struct {
	mu     sync.Mutex
	tasks  map[string]*harmonyCoreDownload
	active map[string]int
}

var harmonyCorePulls = &harmonyCorePullTracker{
	tasks:  make(map[string]*harmonyCoreDownload),
	active: make(map[string]int),
}

func harmonyCoreModelKey(name string) (string, string) {
	trimmed := strings.TrimSpace(name)
	if trimmed == "" {
		return "", ""
	}
	parsed := model.ParseName(trimmed)
	if !parsed.IsValid() {
		return trimmed, trimmed
	}
	display := parsed.DisplayShortest()
	if display == "" {
		display = trimmed
	}
	return parsed.String(), display
}

func harmonyTrackPull(name string, fn func(api.ProgressResponse)) (func(api.ProgressResponse), func(error)) {
	key, display := harmonyCoreModelKey(name)
	if key == "" {
		return fn, func(error) {}
	}
	now := time.Now().UTC()
	harmonyCorePulls.mu.Lock()
	prev := harmonyCorePulls.tasks[key]
	created := now
	if prev != nil {
		created = prev.CreatedAt
	}
	harmonyCorePulls.tasks[key] = &harmonyCoreDownload{
		Model:     display,
		Status:    "downloading",
		Digests:   make(map[string]harmonyCoreDigestProgress),
		CreatedAt: created,
		UpdatedAt: now,
	}
	harmonyCorePulls.active[key]++
	harmonyCorePulls.mu.Unlock()

	wrapped := func(resp api.ProgressResponse) {
		harmonyCorePulls.mu.Lock()
		if task := harmonyCorePulls.tasks[key]; task != nil {
			if resp.Digest != "" {
				p := task.Digests[resp.Digest]
				if resp.Total > 0 {
					p.Total = resp.Total
				}
				if resp.Completed > 0 || p.Completed == 0 {
					p.Completed = resp.Completed
				}
				task.Digests[resp.Digest] = p
			}
			task.UpdatedAt = time.Now().UTC()
		}
		harmonyCorePulls.mu.Unlock()
		if fn != nil {
			fn(resp)
		}
	}

	var once sync.Once
	finish := func(err error) {
		once.Do(func() {
			harmonyCorePulls.mu.Lock()
			defer harmonyCorePulls.mu.Unlock()
			if harmonyCorePulls.active[key] > 1 {
				harmonyCorePulls.active[key]--
				return
			}
			delete(harmonyCorePulls.active, key)
			task := harmonyCorePulls.tasks[key]
			if task == nil {
				return
			}
			if err == nil {
				delete(harmonyCorePulls.tasks, key)
				return
			}
			task.UpdatedAt = time.Now().UTC()
			if errors.Is(err, context.Canceled) {
				task.Status = "paused"
				task.Error = ""
			} else {
				task.Status = "failed"
				task.Error = err.Error()
			}
		})
	}
	return wrapped, finish
}

func (t *harmonyCorePullTracker) snapshot() []*harmonyCoreDownload {
	t.mu.Lock()
	defer t.mu.Unlock()
	out := make([]*harmonyCoreDownload, 0, len(t.tasks))
	for _, task := range t.tasks {
		cp := *task
		cp.Digests = make(map[string]harmonyCoreDigestProgress, len(task.Digests))
		for k, v := range task.Digests {
			cp.Digests[k] = v
		}
		out = append(out, &cp)
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].CreatedAt.Equal(out[j].CreatedAt) {
			return out[i].Model < out[j].Model
		}
		return out[i].CreatedAt.Before(out[j].CreatedAt)
	})
	return out
}

func (t *harmonyCorePullTracker) forget(name string) int {
	key, _ := harmonyCoreModelKey(name)
	if key == "" {
		return http.StatusBadRequest
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.active[key] > 0 {
		return http.StatusConflict
	}
	if _, ok := t.tasks[key]; !ok {
		return http.StatusNotFound
	}
	delete(t.tasks, key)
	return http.StatusNoContent
}

func registerHarmonyPullRoutes(r *gin.Engine) {
	r.GET("/api/harmony/active-pulls", func(c *gin.Context) {
		c.Header("Cache-Control", "no-store")
		c.JSON(http.StatusOK, gin.H{"downloads": harmonyCorePulls.snapshot()})
	})
	r.DELETE("/api/harmony/active-pulls", func(c *gin.Context) {
		var body struct {
			Model string `json:"model"`
		}
		if err := c.ShouldBindJSON(&body); err != nil {
			c.JSON(http.StatusBadRequest, gin.H{"error": "invalid model request"})
			return
		}
		status := harmonyCorePulls.forget(body.Model)
		if status == http.StatusNoContent {
			c.Status(http.StatusNoContent)
			return
		}
		c.JSON(status, gin.H{"error": http.StatusText(status)})
	})
}
