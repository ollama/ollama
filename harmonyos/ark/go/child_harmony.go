//go:build harmonyos && harmony_ark

package main

import "C"

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"syscall"

	"github.com/ollama/ollama/cmd"
	child "github.com/ollama/ollama/internal/harmonychild"
	"github.com/ollama/ollama/server"
)

//export HarmonyCore
func HarmonyCore(home, ca *C.char, port, ctrl, channel C.int) {
	child.Init(int(ctrl))
	conn := child.OpenChannel(int(channel))
	defer conn.Close()
	child.Setup(C.GoString(home), C.GoString(ca), int(port))
	os.Args = []string{"ollama", "serve"}
	if err := serveArk(conn); err != nil {
		fmt.Fprintln(os.Stderr, "Ollama core:", err)
	}
}

func serveArk(conn *os.File) error {
	var opt child.CoreOptions
	if err := json.NewDecoder(io.LimitReader(conn, 16384)).Decode(&opt); err != nil {
		return err
	}
	expected := os.Getenv("OLLAMA_HOST")
	_, port, err := net.SplitHostPort(expected)
	wildcard := net.JoinHostPort("0.0.0.0", port)
	if err != nil || (opt.Bind != expected && opt.Bind != wildcard) {
		return errors.New("invalid selected bind address")
	}
	os.Setenv("OLLAMA_HOST", opt.Bind)
	os.Setenv("OLLAMA_MODELS", opt.Models)
	if opt.Browser {
		os.Setenv("OLLAMA_ORIGINS", "*")
	}
	if opt.Context != "0" {
		os.Setenv("OLLAMA_CONTEXT_LENGTH", opt.Context)
	}
	if opt.NoCloud {
		os.Setenv("OLLAMA_NO_CLOUD", "1")
	} else {
		os.Setenv("OLLAMA_NO_CLOUD", "0")
	}
	if err := cmd.HarmonyInitializeKeypair(); err != nil {
		return err
	}
	ln, err := net.Listen("tcp", opt.Bind)
	if err != nil {
		return err
	}
	defer ln.Close()
	if ln.Addr().String() != opt.Bind && opt.Bind != wildcard {
		return errors.New("unexpected listener")
	}
	if err = json.NewEncoder(conn).Encode(child.Bind{PID: os.Getpid(), Address: opt.Bind}); err != nil {
		return err
	}
	go func() {
		var stop [1]byte
		conn.Read(stop[:])
		// The supervisor closes its private control channel on Stop or exit.
		_ = syscall.Kill(os.Getpid(), syscall.SIGINT)
	}()
	err = server.Serve(ln)
	if errors.Is(err, http.ErrServerClosed) {
		return nil
	}
	return err
}
