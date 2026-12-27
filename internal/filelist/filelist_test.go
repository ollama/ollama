package filelist

import "testing"

func TestRecursiveIgnores(t *testing.T) {
	for _, tc := range []struct {
		pattern, name string
		want          bool
	}{
		{"**/*.log", "app.log", true},
		{"src/**/generated.*", "src/a/b/generated.go", true},
		{"src/*/generated.*", "src/a/b/generated.go", false},
		{"src/**/file/?.go", "src/file/file/é.go", true},
		{"**/lib/**/data[0-9]", "pkg/lib/local/lib/data9", true},
		{"**/lib/**/data[0-9]", "pkg/lib/local/lib/datax", false},
	} {
		if got := matchPath(tc.pattern, tc.name); got != tc.want {
			t.Errorf("match %q against %q = %v, want %v", tc.pattern, tc.name, got, tc.want)
		}
	}
}
