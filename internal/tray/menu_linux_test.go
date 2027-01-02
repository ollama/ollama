//go:build linux

package tray

import (
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/api"

	"github.com/ollama/ollama/internal/service"
)

func findItem(root *menuItem, id int32) *menuItem {
	if root == nil {
		return nil
	}
	if root.id == id {
		return root
	}
	for _, child := range root.children {
		if found := findItem(child, id); found != nil {
			return found
		}
	}
	return nil
}

func hasItem(root *menuItem, label string) bool {
	if root == nil {
		return false
	}
	if strings.Contains(root.label, label) {
		return true
	}
	for _, child := range root.children {
		if hasItem(child, label) {
			return true
		}
	}
	return false
}

func noHandlers() menuHandlers { return menuHandlers{} }

func TestBuildMenuSystemRunningIsReadOnly(t *testing.T) {
	st := service.Status{
		Mode:          service.ModeSystem,
		CanManage:     false,
		Running:       true,
		ServiceActive: true,
		Endpoint:      "http://127.0.0.1:11434",
		Version:       "0.12.3",
		Models:        []service.RunningModel{{Name: "llama3.2:latest"}},
	}
	root := buildMenu(st, "", noHandlers())
	if item := findItem(root, idStart); item != nil {
		t.Errorf("system mode must not offer Start: %+v", item)
	}
	if item := findItem(root, idStop); item != nil {
		t.Errorf("system mode must not offer Stop: %+v", item)
	}
	if item := findItem(root, idRestart); item != nil {
		t.Errorf("system mode must not offer Restart: %+v", item)
	}
	if hint := findItem(root, idHint); hint == nil || !strings.Contains(hint.label, "system service") {
		t.Errorf("expected a system service hint, got %+v", hint)
	}
	if !hasItem(root, "read-only") {
		t.Error("expected the header to mention read-only")
	}
}

func TestBuildMenuUserRunningOffersControlAndUnload(t *testing.T) {
	st := service.Status{
		Mode:          service.ModeUser,
		CanManage:     true,
		Running:       true,
		ServiceActive: true,
		Endpoint:      "http://127.0.0.1:11434",
		Version:       "0.12.3",
		Models: []service.RunningModel{{
			Name:          "llama3.2:latest",
			Size:          4_000_000_000,
			SizeVRAM:      4_000_000_000,
			ContextLength: 4096,
			ExpiresAt:     time.Now().Add(5 * time.Minute),
			Details:       api.ModelDetails{ParameterSize: "8B", QuantizationLevel: "Q4_K_M"},
		}},
	}
	root := buildMenu(st, "", noHandlers())
	for _, id := range []int32{idStop, idRestart} {
		if item := findItem(root, id); item == nil || !item.enabled {
			t.Errorf("expected enabled item %d in user mode", id)
		}
	}
	if item := findItem(root, idStart); item != nil {
		t.Errorf("running user service must not offer Start: %+v", item)
	}
	model := findItem(root, idModelBase)
	if model == nil {
		t.Fatal("expected a running model item")
	}
	if !hasItem(model, "Unload") {
		t.Error("expected an Unload action in user mode")
	}
	if !hasItem(model, "Context: 4096") {
		t.Error("expected model details")
	}
}

func TestBuildMenuUserStoppedOffersStart(t *testing.T) {
	st := service.Status{
		Mode:      service.ModeUser,
		CanManage: true,
		Endpoint:  "http://127.0.0.1:11434",
	}
	root := buildMenu(st, "", noHandlers())
	if item := findItem(root, idStart); item == nil || !item.enabled {
		t.Error("expected an enabled Start item")
	}
	if item := findItem(root, idStop); item != nil {
		t.Errorf("stopped user service must not offer Stop: %+v", item)
	}
}

func TestBuildMenuUserServiceActiveWithoutAPI(t *testing.T) {
	st := service.Status{
		Mode:          service.ModeUser,
		CanManage:     true,
		ServiceActive: true,
		Endpoint:      "http://127.0.0.1:11434",
	}
	root := buildMenu(st, "", noHandlers())
	if item := findItem(root, idStop); item == nil {
		t.Error("expected Stop while the service is active")
	}
	if item := findItem(root, idStart); item != nil {
		t.Errorf("service active must not offer Start: %+v", item)
	}
	if !strings.Contains(findItem(root, idHeader).label, "API unavailable") {
		t.Errorf("unexpected header: %q", findItem(root, idHeader).label)
	}
	if hint := findItem(root, idLogHint); hint == nil || !strings.Contains(hint.label, "journalctl") {
		t.Errorf("expected a journal hint, got %+v", hint)
	}
}

func TestBuildMenuRemoteIsReadOnly(t *testing.T) {
	st := service.Status{
		Mode:     service.ModeRemote,
		Running:  true,
		Endpoint: "http://192.0.2.1:11434",
	}
	root := buildMenu(st, "", noHandlers())
	if findItem(root, idStart) != nil || findItem(root, idStop) != nil || findItem(root, idRestart) != nil {
		t.Error("remote mode must not offer service controls")
	}
	if hint := findItem(root, idHint); hint == nil || !strings.Contains(hint.label, "remote") {
		t.Errorf("expected a remote hint, got %+v", hint)
	}
}

func TestBuildMenuBusy(t *testing.T) {
	st := service.Status{Mode: service.ModeUser, CanManage: true, Endpoint: "http://127.0.0.1:11434"}
	root := buildMenu(st, "Starting", noHandlers())
	if header := findItem(root, idHeader); header == nil || !strings.Contains(header.label, "Starting...") {
		t.Errorf("unexpected header: %+v", header)
	}
	if findItem(root, idStart) != nil || findItem(root, idStop) != nil {
		t.Error("busy state must not offer service controls")
	}
}

func TestBuildMenuWithApp(t *testing.T) {
	opened := ""
	h := noHandlers()
	h.Open = func(path string) { opened = path }
	root := buildMenu(service.Status{Mode: service.ModeUser, CanManage: true, Endpoint: "http://127.0.0.1:11434"}, "", h)

	openItem := findItem(root, idOpen)
	if openItem == nil || openItem.label != "Open Ollama" {
		t.Fatalf("unexpected open item: %+v", openItem)
	}
	settingsItem := findItem(root, idSettings)
	if settingsItem == nil || settingsItem.label != "Settings" {
		t.Fatalf("unexpected settings item: %+v", settingsItem)
	}

	openItem.onClick()
	if opened != "/" {
		t.Errorf("Open Ollama path = %q, want /", opened)
	}
	settingsItem.onClick()
	if opened != "/settings" {
		t.Errorf("Settings path = %q, want /settings", opened)
	}
}

func TestBuildMenuInstallService(t *testing.T) {
	h := noHandlers()
	installed := false
	h.InstallService = func() { installed = true }

	root := buildMenu(service.Status{Mode: service.ModeApp, CanManage: true, Endpoint: "http://127.0.0.1:11434"}, "", h)
	item := findItem(root, idInstallSvc)
	if item == nil || item.label != "Install as a user service" {
		t.Fatalf("unexpected install item: %+v", item)
	}
	item.onClick()
	if !installed {
		t.Fatal("install callback was not called")
	}

	systemRoot := buildMenu(service.Status{Mode: service.ModeSystem, Endpoint: "http://127.0.0.1:11434"}, "", h)
	if findItem(systemRoot, idInstallSvc) != nil {
		t.Fatal("system mode must not offer to install a user service")
	}
}

func TestMenuIDsAreUniqueWithApp(t *testing.T) {
	h := noHandlers()
	h.Open = func(string) {}
	models := []service.RunningModel{{Name: "llama3.2:latest", Size: 1, SizeVRAM: 1, ExpiresAt: time.Now().Add(time.Minute)}}
	root := buildMenu(service.Status{
		Mode:          service.ModeUser,
		CanManage:     true,
		Running:       true,
		ServiceActive: true,
		Endpoint:      "http://127.0.0.1:11434",
		Models:        models,
	}, "", h)

	seen := map[int32]bool{}
	var walk func(*menuItem)
	walk = func(m *menuItem) {
		if seen[m.id] {
			t.Errorf("duplicate menu id %d", m.id)
		}
		seen[m.id] = true
		for _, child := range m.children {
			walk(child)
		}
	}
	walk(root)
}

func TestMenuIDsAreUnique(t *testing.T) {
	models := make([]service.RunningModel, 0, 10)
	for i := range 10 {
		models = append(models, service.RunningModel{
			Name:          "model-" + string(rune('a'+i)),
			Size:          int64(1_000_000 * (i + 1)),
			SizeVRAM:      int64(500_000 * (i + 1)),
			ContextLength: 4096,
			ExpiresAt:     time.Now().Add(time.Duration(i+1) * time.Minute),
			Details:       api.ModelDetails{ParameterSize: "8B", QuantizationLevel: "Q4"},
		})
	}
	statuses := []service.Status{
		{Mode: service.ModeUser, CanManage: true, Running: true, ServiceActive: true, Models: models},
		{Mode: service.ModeSystem, Running: true, ServiceActive: true, Models: models},
		{Mode: service.ModeUser, CanManage: true, ServiceActive: true},
		{Mode: service.ModeNone, CanManage: true},
		{Mode: service.ModeRemote, Running: true},
	}
	for i, st := range statuses {
		root := buildMenu(st, "", noHandlers())
		seen := map[int32]bool{}
		var walk func(*menuItem)
		walk = func(m *menuItem) {
			if seen[m.id] {
				t.Errorf("status %d: duplicate menu id %d", i, m.id)
			}
			seen[m.id] = true
			for _, child := range m.children {
				walk(child)
			}
		}
		walk(root)
	}
}

func TestBuildMenuNoRunningModels(t *testing.T) {
	st := service.Status{Mode: service.ModeUser, CanManage: true, Running: true, Endpoint: "http://127.0.0.1:11434"}
	root := buildMenu(st, "", noHandlers())
	models := findItem(root, idModels)
	if models == nil {
		t.Fatal("expected a running models submenu")
	}
	if item := findItem(models, idNoModel); item == nil || item.label != "No models loaded" {
		t.Errorf("unexpected empty-model item: %+v", item)
	}
}

func TestIndexMenuInvalidatesStaleModelIDs(t *testing.T) {
	tray := &tray{nextDynamic: 1000}
	h := menuHandlers{Unload: func(string) {}}

	first := buildMenu(service.Status{Running: true, Models: []service.RunningModel{{Name: "old-model"}}}, "", h)
	tray.indexMenu(first)
	stale := int32(0)
	for id, item := range tray.items {
		if item.label == "old-model" {
			stale = id
		}
	}
	if stale == 0 {
		t.Fatal("model item not found")
	}

	second := buildMenu(service.Status{Running: true, Models: []service.RunningModel{{Name: "new-model"}}}, "", h)
	tray.indexMenu(second)
	if _, ok := tray.items[stale]; ok {
		t.Errorf("stale model id %d still resolves after the list changed", stale)
	}
}

func TestEventGroupEmpty(t *testing.T) {
	tray := &tray{}
	failed, err := tray.eventGroup(nil)
	if err != nil {
		t.Fatalf("eventGroup: %v", err)
	}
	if failed == nil || len(failed) != 0 {
		t.Errorf("failed = %#v, want an empty slice", failed)
	}
}

func TestLongModelNameIsTruncated(t *testing.T) {
	name := "qwen2.5-coder:1.5b-base-q4_K_M"
	root := buildMenu(service.Status{Running: true, Models: []service.RunningModel{{Name: name}}}, "", menuHandlers{})

	var models *menuItem
	for _, item := range root.children {
		if item.label == "Running models" {
			models = item
		}
	}
	if models == nil || len(models.children) == 0 {
		t.Fatal("running models submenu not found")
	}
	item := models.children[0]
	if got := len([]rune(item.label)); got > 28 {
		t.Errorf("model label has %d runes, want at most 28", got)
	}
	found := false
	for _, child := range item.children {
		if child.label == "Model: "+name {
			found = true
		}
	}
	if !found {
		t.Errorf("full model name missing from details: %#v", item.children)
	}
}

func TestTruncate(t *testing.T) {
	if got := truncate("hello", 3); got != "hel" {
		t.Errorf("truncate short limit = %q", got)
	}
	if got := truncate("hello world", 8); got != "hello..." {
		t.Errorf("truncate = %q", got)
	}
	if got := truncate("héllo", 10); got != "héllo" {
		t.Errorf("truncate unicode = %q", got)
	}
}
