// OllamaUpdate installs a single macOS desktop update and exits.
package main

import (
	"log"
	"os"

	"github.com/ollama/ollama/app/internal/macupdate"
)

func main() {
	if len(os.Args) != 3 || os.Geteuid() != 0 {
		os.Exit(1)
	}
	if err := macupdate.RunAuthorizedInstall(os.Args[1], os.Args[2]); err != nil {
		log.Fatal(err)
	}
}
