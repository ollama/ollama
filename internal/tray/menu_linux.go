//go:build linux

package tray

import (
	"fmt"
	"strconv"
	"strings"

	"github.com/godbus/dbus/v5"

	"github.com/ollama/ollama/format"

	"github.com/ollama/ollama/internal/service"
)

const (
	idRoot      int32 = 0
	idHeader    int32 = 1
	idSep1      int32 = 2
	idVersion   int32 = 3
	idEndpoint  int32 = 4
	idInstalled int32 = 5
	idModels    int32 = 6
	idSep2      int32 = 7
	idSep3      int32 = 8
	idSep0      int32 = 9
	idOpen      int32 = 10
	idSettings  int32 = 11
	idModelBase int32 = 20

	idStart      int32 = 100
	idStop       int32 = 101
	idRestart    int32 = 102
	idRefresh    int32 = 103
	idQuit       int32 = 104
	idHint       int32 = 105
	idError      int32 = 106
	idNoModel    int32 = 107
	idLogHint    int32 = 108
	idMore       int32 = 109
	idInstallSvc int32 = 12
)

const maxModelItems = 8

type menuItem struct {
	id       int32
	label    string
	enabled  bool
	visible  bool
	sep      bool
	children []*menuItem
	onClick  func()
}

type menuHandlers struct {
	Open           func(string)
	Start          func()
	Stop           func()
	Restart        func()
	Refresh        func()
	Quit           func()
	Unload         func(string)
	InstallService func()
}

func buildMenu(st service.Status, busy string, h menuHandlers) *menuItem {
	root := &menuItem{id: idRoot, visible: false, enabled: true}
	add := func(m *menuItem) { root.children = append(root.children, m) }
	separatorIDs := []int32{idSep0, idSep1, idSep2, idSep3}
	separatorIndex := 0
	separator := func() {
		if separatorIndex >= len(separatorIDs) {
			return
		}
		add(&menuItem{id: separatorIDs[separatorIndex], sep: true})
		separatorIndex++
	}

	if h.Open != nil {
		add(&menuItem{id: idOpen, label: "Open Ollama", enabled: true, visible: true, onClick: func() { h.Open("/") }})
		add(&menuItem{id: idSettings, label: "Settings", enabled: true, visible: true, onClick: func() { h.Open("/settings") }})
		separator()
	}

	header := "Ollama - " + st.Summary()
	if busy != "" {
		header = "Ollama - " + busy + "..."
	}
	add(&menuItem{id: idHeader, label: header, enabled: false, visible: true})

	if st.Error != "" {
		add(&menuItem{id: idError, label: truncate("Error: "+st.Error, 120), enabled: false, visible: true})
	}

	separator()
	if st.Version != "" {
		add(&menuItem{id: idVersion, label: "Version: " + st.Version, enabled: false, visible: true})
	}
	add(&menuItem{id: idEndpoint, label: "Endpoint: " + st.Endpoint, enabled: false, visible: true})
	if st.Running {
		add(&menuItem{id: idInstalled, label: fmt.Sprintf("Installed models: %d", st.InstalledModels), enabled: false, visible: true})
	}

	if st.Running {
		models := &menuItem{id: idModels, label: "Running models", enabled: true, visible: true}
		if len(st.Models) == 0 {
			models.children = []*menuItem{{id: idNoModel, label: "No models loaded", enabled: false, visible: true}}
		} else {
			for i, m := range st.Models {
				if i >= maxModelItems {
					break
				}
				// Long model names leave no room for the submenu arrow on hosts
				// that cap the popup width near a screen edge.
				const maxModelLabel = 28
				label := truncate(m.Name, maxModelLabel)
				item := &menuItem{id: idModelBase + int32(i*10), label: label, enabled: true, visible: true}
				nextID := item.id + 1
				addDetail := func(label string) {
					item.children = append(item.children, &menuItem{id: nextID, label: label, enabled: false, visible: true})
					nextID++
				}
				if label != m.Name {
					addDetail("Model: " + m.Name)
				}
				if m.Size > 0 {
					addDetail("Size: " + format.HumanBytes(m.Size))
				}
				if m.SizeVRAM > 0 {
					label := "VRAM: " + format.HumanBytes(m.SizeVRAM)
					if gpu := service.GPULabel(m); gpu != "" {
						label += " (" + gpu + ")"
					}
					addDetail(label)
				}
				if m.ContextLength > 0 {
					addDetail("Context: " + strconv.Itoa(m.ContextLength))
				}
				if expires := service.ExpiresLabel(m); expires != "" {
					addDetail("Expires: " + expires)
				}
				if m.Details.ParameterSize != "" {
					addDetail("Parameters: " + m.Details.ParameterSize)
				}
				if m.Details.QuantizationLevel != "" {
					addDetail("Quantization: " + m.Details.QuantizationLevel)
				}
				if st.CanManage {
					name := m.Name
					item.children = append(item.children, &menuItem{
						id:      nextID,
						label:   "Unload",
						enabled: true,
						visible: true,
						onClick: func() {
							if h.Unload != nil {
								h.Unload(name)
							}
						},
					})
				}
				models.children = append(models.children, item)
			}
			if len(st.Models) > maxModelItems {
				models.children = append(models.children, &menuItem{
					id:      idMore,
					label:   fmt.Sprintf("... and %d more", len(st.Models)-maxModelItems),
					enabled: false,
					visible: true,
				})
			}
		}
		add(models)
	}

	if st.ServiceActive && !st.Running {
		switch st.Mode {
		case service.ModeUser:
			add(&menuItem{id: idLogHint, label: "Check logs: journalctl --user -u ollama", enabled: false, visible: true})
		case service.ModeSystem:
			add(&menuItem{id: idLogHint, label: "Check logs: journalctl -u ollama", enabled: false, visible: true})
		}
	}

	separator()
	switch {
	case busy != "":
		add(&menuItem{id: idHint, label: busy + "...", enabled: false, visible: true})
	case st.CanManage:
		if st.ServiceActive {
			add(&menuItem{id: idStop, label: "Stop Ollama", enabled: true, visible: true, onClick: h.Stop})
			add(&menuItem{id: idRestart, label: "Restart Ollama", enabled: true, visible: true, onClick: h.Restart})
		} else {
			add(&menuItem{id: idStart, label: "Start Ollama", enabled: true, visible: true, onClick: h.Start})
		}
	default:
		add(&menuItem{id: idHint, label: truncate(st.Hint(), 120), enabled: false, visible: true})
	}

	if h.InstallService != nil && busy == "" && (st.Mode == service.ModeApp || st.Mode == service.ModeNone) {
		add(&menuItem{id: idInstallSvc, label: "Install as a user service", enabled: true, visible: true, onClick: h.InstallService})
	}

	separator()
	add(&menuItem{id: idRefresh, label: "Refresh", enabled: true, visible: true, onClick: h.Refresh})
	add(&menuItem{id: idQuit, label: "Quit", enabled: true, visible: true, onClick: h.Quit})
	return root
}

func (m *menuItem) project() map[string]dbus.Variant {
	if m.sep {
		return map[string]dbus.Variant{"type": dbus.MakeVariant("separator")}
	}
	props := map[string]dbus.Variant{
		"label":   dbus.MakeVariant(m.label),
		"enabled": dbus.MakeVariant(m.enabled),
		"visible": dbus.MakeVariant(m.visible),
	}
	if len(m.children) > 0 {
		props["children-display"] = dbus.MakeVariant("submenu")
	}
	return props
}

func menuSignature(root *menuItem) string {
	var b strings.Builder
	var walk func(*menuItem)
	walk = func(m *menuItem) {
		fmt.Fprintf(&b, "%d|%t|%t|%t|%s\n", m.id, m.enabled, m.visible, m.sep, m.label)
		for _, c := range m.children {
			walk(c)
		}
	}
	walk(root)
	return b.String()
}

func truncate(s string, n int) string {
	r := []rune(s)
	if len(r) <= n {
		return s
	}
	if n <= 3 {
		return string(r[:n])
	}
	return string(r[:n-3]) + "..."
}
