package mlxrunner

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"os"
	"os/signal"
	"strconv"
	"syscall"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/logutil"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/mlx/mlxthread"
	"github.com/ollama/ollama/mlxrunner/sample"
	"github.com/ollama/ollama/types/errtypes"
)

func Execute(args []string) error {
	slog.SetDefault(logutil.NewLogger(os.Stderr, envconfig.LogLevel()))

	var (
		modelName        string
		port             int
		requestedContext int
		otherModels      int64
		parentPipe       bool
	)

	flagSet := flag.NewFlagSet("mlxrunner", flag.ExitOnError)
	flagSet.StringVar(&modelName, "model", "", "Model name")
	flagSet.IntVar(&port, "port", 0, "Port to listen on")
	flagSet.IntVar(&requestedContext, "ctx-size", 0, "Context size to report and plan for, or 0 for the most that fits")
	flagSet.Int64Var(&otherModels, "other-models", 0, "Memory that the loaded models use on this GPU")
	flagSet.BoolVar(&parentPipe, "parent-pipe", false, "Stop when the parent closes stdin")
	_ = flagSet.Bool("verbose", false, "Enable debug logging")
	flagSet.Parse(args)
	runnerCtx, cancelRunner := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer cancelRunner()
	if parentPipe {
		slog.Debug("watching MLX runner parent pipe")
		go func() {
			_, err := io.Copy(io.Discard, os.Stdin)
			slog.Debug("MLX runner parent pipe closed", "error", err)
			cancelRunner()
		}()
	}

	if err := run(runnerCtx, modelName, port, requestedContext, otherModels); err != nil {
		return err
	}
	slog.Info("MLX runner stopped")
	return finishProcess()
}

func run(runnerCtx context.Context, modelName string, port, requestedContext int, otherModels int64) error {
	worker, err := mlxthread.Start("mlxrunner", func() error {
		if err := mlx.CheckInit(); err != nil {
			return fmt.Errorf("MLX not available: %w", err)
		}

		gpu := mlx.GPUIsAvailable()
		if mlx.CUDAIsAvailable() {
			// Even the CPU path in a CUDA build uses CUDA managed memory.
			if !gpu {
				return errors.New("MLX CUDA initialization failed: no CUDA device available. Check the NVIDIA GPU and driver")
			}
			if err := mlx.CheckCUDADeviceSupport(); err != nil {
				return fmt.Errorf("MLX CUDA initialization failed: %w", err)
			}
		}

		if gpu {
			mlx.SetDefaultDeviceGPU()
			slog.Info("MLX engine initialized", "MLX version", mlx.Version(), "device", "gpu")
		} else {
			slog.Info("MLX engine initialized", "MLX version", mlx.Version(), "device", "cpu")
		}

		return nil
	})
	if err != nil {
		return err
	}
	defer worker.Stop(context.Background(), func() {
		// MLX requires stream cleanup on the owning thread before it exits.
		slog.Debug("clearing MLX streams")
		mlx.ClearStreams()
		mlx.ClearCache()
	})

	runner := Runner{
		requestedContext: requestedContext,
		otherModels:      otherModels,
		parallel:         int(envconfig.NumParallel()),
		Requests:         make(chan queuedRequest),
		mlxThread:        worker,
	}

	if err := worker.Do(runnerCtx, func() error {
		return runner.Load(modelName)
	}); err != nil {
		return err
	}
	defer worker.Do(context.Background(), func() error { runner.Close(); return nil })

	readMemory := func() (uint64, error) {
		return uint64(mlx.ActiveMemory() + mlx.CacheMemory()), nil
	}
	initialMemory, err := mlxthread.Call(context.Background(), worker, readMemory)
	if err != nil {
		return err
	}
	memoryCache := newStatusMemoryCache(
		runnerCtx,
		initialMemory,
		time.Now(),
		statusMemoryRefreshWait,
		func() (uint64, error) {
			return mlxthread.Call(runnerCtx, worker, readMemory)
		},
	)

	mux := http.NewServeMux()
	mux.HandleFunc("POST /v1/score", runner.scoreHandler)
	mux.HandleFunc("GET /v1/status", func(w http.ResponseWriter, r *http.Request) {
		resp := statusResponse{
			Status:        0,
			Progress:      100,
			ContextLength: runner.servingContext,
			FullMemory:    runner.fullMemory,
			Memory:        memoryCache.Memory(),
		}
		if em, ok := runner.Model.(interface{ EmbeddingDimensions() []int }); ok {
			resp.EmbeddingDimensions = em.EmbeddingDimensions()
		}
		if err := json.NewEncoder(w).Encode(resp); err != nil {
			slog.Error("Failed to encode response", "error", err)
			http.Error(w, "Internal Server Error", http.StatusInternalServerError)
			return
		}
	})

	mux.HandleFunc("/v1/models", func(w http.ResponseWriter, r *http.Request) {
		switch r.Method {
		case "POST":
			fallthrough
		case "GET":
			if err := json.NewEncoder(w).Encode(map[string]any{
				"Success": true,
			}); err != nil {
				slog.Error("Failed to encode response", "error", err)
				http.Error(w, "Internal Server Error", http.StatusInternalServerError)
				return
			}
		case "DELETE":
			// TODO: cleanup model and cache
		}
	})

	admission := make(chan struct{}, runner.parallel+int(envconfig.MaxQueue()))
	mux.HandleFunc("POST /v1/completions", func(w http.ResponseWriter, r *http.Request) {
		if runner.Sampler == nil {
			http.Error(w, "this model does not support text generation", http.StatusBadRequest)
			return
		}
		select {
		case admission <- struct{}{}:
			defer func() { <-admission }()
		default:
			http.Error(w, "runner queue is full", http.StatusServiceUnavailable)
			return
		}
		request := request{Responses: make(chan CompletionResponse, 8)}

		if err := json.NewDecoder(r.Body).Decode(&request.CompletionRequest); err != nil {
			slog.Error("Failed to decode request", "error", err)
			http.Error(w, "Bad Request", http.StatusBadRequest)
			return
		}

		request.SamplerOpts = sample.Options{
			Temperature:      request.Options.Temperature,
			TopP:             request.Options.TopP,
			MinP:             request.Options.MinP,
			TopK:             request.Options.TopK,
			RepeatLastN:      request.Options.RepeatLastN,
			RepeatPenalty:    request.Options.RepeatPenalty,
			PresencePenalty:  request.Options.PresencePenalty,
			FrequencyPenalty: request.Options.FrequencyPenalty,
			Seed:             request.Options.Seed,
			UseSeed:          request.Options.Seed >= 0,
			Logprobs:         request.Logprobs,
			TopLogprobs:      request.TopLogprobs,
		}

		if err := runner.Prepare(&request); err != nil {
			writePrepareError(w, err)
			return
		}

		var cancel context.CancelFunc
		request.Ctx, cancel = context.WithCancel(r.Context())
		defer cancel()

		select {
		case <-r.Context().Done():
			// Never queued, so the runner will not close the grammar.
			request.Grammar.close()
			return
		case runner.Requests <- request:
		}

		w.Header().Set("Content-Type", "application/jsonl")
		w.WriteHeader(http.StatusOK)
		if f, ok := w.(http.Flusher); ok {
			f.Flush() // tells the client that a slot took the request
		}
		enc := json.NewEncoder(w)
		for {
			select {
			case <-r.Context().Done():
				return
			case response, ok := <-request.Responses:
				if !ok {
					return
				}

				if err := enc.Encode(response); err != nil {
					slog.Error("Failed to encode response", "error", err)
					return
				}

				if f, ok := w.(http.Flusher); ok {
					f.Flush()
				}
			}
		}
	})

	mux.HandleFunc("POST /v1/tokenize", runner.handleTokenize)

	mux.HandleFunc("POST /v1/detokenize", func(w http.ResponseWriter, r *http.Request) {
		if runner.Tokenizer == nil {
			http.Error(w, "this model does not support text tokenization", http.StatusBadRequest)
			return
		}
		var tokens []int32
		if err := json.NewDecoder(r.Body).Decode(&tokens); err != nil {
			http.Error(w, "Bad Request", http.StatusBadRequest)
			return
		}
		if err := json.NewEncoder(w).Encode(runner.Tokenizer.Decode(tokens)); err != nil {
			slog.Error("Failed to encode response", "error", err)
			http.Error(w, "Internal Server Error", http.StatusInternalServerError)
		}
	})

	mux.HandleFunc("POST /v1/embeddings", runner.handleEmbed)
	mux.HandleFunc("POST /v1/audio/speech", runner.speechHandler)

	for source, target := range map[string]string{
		"GET /health":      "/v1/status",
		"POST /load":       "/v1/models",
		"POST /completion": "/v1/completions",
	} {
		mux.Handle(source, http.RedirectHandler(target, http.StatusPermanentRedirect))
	}

	// This runner owns scheduling, so its local process stop ends the round
	// stream. A split follower instead runs until its leader ends that stream
	// and passes nil for the local stop channel.
	return runner.Run(context.WithoutCancel(runnerCtx), runnerCtx.Done(), "127.0.0.1", strconv.Itoa(port), http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		recorder := &statusRecorder{ResponseWriter: w, code: http.StatusOK}
		t := time.Now()
		mux.ServeHTTP(recorder, r)

		var level slog.Level
		switch {
		case recorder.code >= 500:
			level = slog.LevelError
		case recorder.code >= 400:
			level = slog.LevelWarn
		case recorder.code >= 300:
			return
		}

		slog.Log(r.Context(), level, "ServeHTTP", "method", r.Method, "path", r.URL.Path, "took", time.Since(t), "status", recorder.Status())
	}))
}

func writePrepareError(w http.ResponseWriter, err error) {
	var tooLong errtypes.PromptTooLongError
	var status api.StatusError
	switch {
	case errors.As(err, &tooLong) && tooLong.Valid():
		// Keep any model-specific prefix on the native message.
		tooLong.Message = err.Error()
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusBadRequest)
		_ = json.NewEncoder(w).Encode(tooLong)
	case errors.As(err, &status):
		http.Error(w, status.ErrorMessage, status.StatusCode)
	default:
		http.Error(w, err.Error(), http.StatusBadRequest)
	}
}

type statusRecorder struct {
	http.ResponseWriter
	code int
}

func (w *statusRecorder) WriteHeader(code int) {
	w.code = code
	w.ResponseWriter.WriteHeader(code)
}

func (w *statusRecorder) Status() string {
	return strconv.Itoa(w.code) + " " + http.StatusText(w.code)
}

// Unwrap lets net/http's ResponseController reach deadlines and other controls.
func (w *statusRecorder) Unwrap() http.ResponseWriter { return w.ResponseWriter }

func (w *statusRecorder) FlushError() error {
	return http.NewResponseController(w.ResponseWriter).Flush()
}

func (w *statusRecorder) Flush() { _ = w.FlushError() }

// handleTokenize tokenizes a plain text body, or a JSON tokenizeRequest.
func (r *Runner) handleTokenize(w http.ResponseWriter, req *http.Request) {
	if r.Tokenizer == nil {
		http.Error(w, "this model does not support text tokenization", http.StatusBadRequest)
		return
	}
	var b bytes.Buffer
	if _, err := io.Copy(&b, req.Body); err != nil {
		slog.Error("Failed to read request body", "error", err)
		http.Error(w, "Bad Request", http.StatusBadRequest)
		return
	}

	var tokens []int32
	if req.Header.Get("Content-Type") == "application/json" {
		var body tokenizeRequest
		if err := json.Unmarshal(b.Bytes(), &body); err != nil {
			http.Error(w, "Bad Request", http.StatusBadRequest)
			return
		}
		tokens = newPromptText(body.Prompt, body.Segments).encode(r.Tokenizer, 0, len(body.Prompt), r.Tokenizer.AddBOS())
	} else {
		tokens = r.Tokenizer.Encode(b.String(), r.Tokenizer.AddBOS())
	}

	if err := json.NewEncoder(w).Encode(tokens); err != nil {
		slog.Error("Failed to encode response", "error", err)
		http.Error(w, "Internal Server Error", http.StatusInternalServerError)
	}
}
