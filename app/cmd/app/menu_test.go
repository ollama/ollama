//go:build windows || darwin

package main

import "testing"

func TestMenuSnapshot(t *testing.T) {
	defer setContextMenuItems(nil)
	setContextMenuItems([]contextMenuItem{{Label: "Rename", Enabled: true}, {Separator: true}, {Label: "Remove"}})
	first := copyMenuItems()
	defer freeMenuItems(first)
	if len(first) != 3 || first[0].enabled != 1 || first[0].label == nil || first[1].separator != 1 || first[1].label != nil || first[2].enabled != 0 {
		t.Fatal("incorrect native menu")
	}
	for range 1000 {
		setContextMenuItems([]contextMenuItem{{Label: "Éditer", Enabled: true}})
		items := copyMenuItems()
		if len(items) != 1 || items[0].label == nil || items[0].label == first[0].label {
			freeMenuItems(items)
			t.Fatal("independent copies expected")
		}
		freeMenuItems(items)
	}
	setContextMenuItems(nil)
	if items := copyMenuItems(); items != nil {
		freeMenuItems(items)
		t.Fatal("empty menus should not allocate native storage")
	}
	if *first[0].label != 'R' {
		t.Fatal("an outstanding native menu changed after a replacement")
	}
}
