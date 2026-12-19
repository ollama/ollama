//go:build darwin

package main

import (
	"context"
	"errors"
	"maps"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/app/store"
	"github.com/ollama/ollama/cmd/launch"
	"github.com/ollama/ollama/internal/proxy"
	"github.com/ollama/ollama/types/model"
)

func TestClaudeLocalChatModels(t *testing.T) {
	chat := []model.Capability{model.CapabilityCompletion}
	tools := []model.Capability{model.CapabilityCompletion, model.CapabilityTools}
	got, err := claudeLocalChatModels(context.Background(), func(context.Context) (*api.ListResponse, error) {
		return &api.ListResponse{Models: []api.ListModelResponse{
			{Name: "embedding:latest", Capabilities: []model.Capability{model.CapabilityEmbedding}},
			{Name: "phi:latest", Capabilities: chat},
			{Name: "qwen:8b", Capabilities: tools},
			{Name: "unreported:latest"},
			{Name: "cloud:latest", RemoteHost: "https://ollama.com", Capabilities: tools},
			{Name: "remote:latest", RemoteModel: "upstream", Capabilities: tools},
			{Name: "tagged:cloud", Capabilities: tools},
			{Name: "legacy:31b-cloud", Capabilities: tools},
			{Name: "image:latest", Capabilities: []model.Capability{model.CapabilityImage}},
			{Name: "other:latest", Capabilities: tools},
		}}, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	if want := []string{"qwen:8b", "other:latest", "phi:latest"}; !slices.Equal(got, want) {
		t.Fatalf("chat models = %v, want %v", got, want)
	}
}

func TestDefaultClaudeDesktopSelectionFallsBackToLocalChatModel(t *testing.T) {
	previous := claudeLocalChatModelsResolver
	t.Cleanup(func() { claudeLocalChatModelsResolver = previous })
	cloud := proxy.ClaudeDesktopModelsFromRecommendations([]api.ModelRecommendation{
		{Model: "gemma4:31b-cloud", RequiredPlan: "pro"},
	})
	for _, tt := range []struct {
		name       string
		state      proxy.ClaudeDesktopAccessState
		local      []string
		localErr   error
		wantModel  string
		wantLookup bool
	}{
		{name: "cloud off", state: proxy.ClaudeDesktopAccessState{Cloud: proxy.ClaudeDesktopCloudOff}, local: []string{"qwen:8b"}, wantModel: "qwen:8b", wantLookup: true},
		{name: "signed out", state: proxy.ClaudeDesktopAccessState{Cloud: proxy.ClaudeDesktopCloudOn, Account: proxy.ClaudeDesktopAccountSignedOut}, local: []string{"qwen:8b"}, wantModel: "qwen:8b", wantLookup: true},
		{name: "insufficient plan", state: proxy.ClaudeDesktopAccessState{Cloud: proxy.ClaudeDesktopCloudOn, Account: proxy.ClaudeDesktopAccountSignedIn, Plan: "free"}, local: []string{"qwen:8b"}, wantModel: "qwen:8b", wantLookup: true},
		{name: "usable cloud default", state: proxy.ClaudeDesktopAccessState{Cloud: proxy.ClaudeDesktopCloudOn, Account: proxy.ClaudeDesktopAccountSignedIn, Plan: "pro"}, wantModel: "gemma4:31b-cloud"},
		{name: "unverified account retains retry", state: proxy.ClaudeDesktopAccessState{}, wantModel: "gemma4:31b-cloud"},
		{name: "no eligible local model retains error", state: proxy.ClaudeDesktopAccessState{Cloud: proxy.ClaudeDesktopCloudOff}, wantModel: "gemma4:31b-cloud", wantLookup: true},
		{name: "local lookup failed", state: proxy.ClaudeDesktopAccessState{Cloud: proxy.ClaudeDesktopCloudOff}, localErr: errors.New("list unavailable"), wantModel: "gemma4:31b-cloud", wantLookup: true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			lookedUp := false
			claudeLocalChatModelsResolver = func(context.Context) ([]string, error) {
				lookedUp = true
				return tt.local, tt.localErr
			}
			got := proxy.ClaudeDesktopMappings(defaultClaudeDesktopSelection(context.Background(), cloud, tt.state))
			if want := map[string]string{"claude-sonnet-5": tt.wantModel}; !maps.Equal(got, want) {
				t.Fatalf("default mappings = %v, want %v", got, want)
			}
			if lookedUp != tt.wantLookup {
				t.Fatalf("local inventory lookup = %v, want %v", lookedUp, tt.wantLookup)
			}
		})
	}
}

func TestPrepareClaudeDesktopConnectionDefaultsToLocalModelWhenCloudOff(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	previousStore, previousDesktop := appStore, claudeDesktop
	previousInstalled, previousAddr := claudeDesktopInstalled, claudeProxyListenAddr
	previousAccess, previousLocal, previousChat := claudeAccessStateResolver, claudeLocalModelsResolver, claudeLocalChatModelsResolver
	previousLoader := claudeModelsLoader
	appStore = &store.Store{DBPath: filepath.Join(t.TempDir(), "db.sqlite")}
	claudeDesktop = &fakeClaudeDesktopController{configureOnSet: true}
	claudeDesktopInstalled = func() bool { return true }
	claudeProxyListenAddr = "127.0.0.1:0"
	claudeAccessStateResolver = func(context.Context) (proxy.ClaudeDesktopAccessState, error) {
		return proxy.ClaudeDesktopAccessState{Cloud: proxy.ClaudeDesktopCloudOff}, nil
	}
	claudeLocalModelsResolver = func(context.Context) ([]string, error) { return []string{"qwen:8b"}, nil }
	claudeLocalChatModelsResolver = func(context.Context) ([]string, error) { return []string{"qwen:8b"}, nil }
	claudeModelsLoader = func(context.Context) ([]proxy.ClaudeDesktopModel, string) {
		return proxy.ClaudeDesktopModelsFromRecommendations([]api.ModelRecommendation{{Model: "gemma4:31b-cloud", RequiredPlan: "pro"}}), "endpoint"
	}
	claudeProxyMu.Lock()
	previousAvailable, previousSource, previousUpdated := claudeAvailableModels, claudeModelSource, claudeCatalogUpdated
	claudeAvailableModels, claudeModelSource, claudeCatalogUpdated = nil, "", time.Time{}
	claudeProxyMu.Unlock()
	t.Cleanup(func() {
		stopClaudeAppProxy()
		_ = appStore.Close()
		appStore, claudeDesktop = previousStore, previousDesktop
		claudeDesktopInstalled, claudeProxyListenAddr = previousInstalled, previousAddr
		claudeAccessStateResolver, claudeLocalModelsResolver, claudeLocalChatModelsResolver = previousAccess, previousLocal, previousChat
		claudeModelsLoader = previousLoader
		claudeProxyMu.Lock()
		claudeAvailableModels, claudeModelSource, claudeCatalogUpdated = previousAvailable, previousSource, previousUpdated
		clearClaudeProxyFailure()
		claudeProxyMu.Unlock()
	})

	if err := prepareClaudeDesktopConnection(); err != nil {
		t.Fatal(err)
	}
	prepared := getClaudeDesktopConnectionSummary()
	if !prepared.Configured || !prepared.Connected || prepared.Used {
		t.Fatalf("prepared status = %+v, want connected with first-use intro still eligible", prepared)
	}
	if got := claudeAppProxy.Models(); len(got) != 1 || got[0].OllamaModel != "qwen:8b" || got[0].Cloud {
		t.Fatalf("gateway models = %+v, want local qwen:8b", got)
	}
	if got := launch.ClaudeDesktopModels(); len(got) != 0 {
		t.Fatalf("automatic default changed saved selection: %v", got)
	}
}

func TestPrepareClaudeDesktopConnectionFailureExposesRecoverySettings(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	previousStore, previousDesktop := appStore, claudeDesktop
	previousInstalled, previousAddr := claudeDesktopInstalled, claudeProxyListenAddr
	previousAccess, previousLocal, previousChat := claudeAccessStateResolver, claudeLocalModelsResolver, claudeLocalChatModelsResolver
	previousLoader := claudeModelsLoader
	appStore = &store.Store{DBPath: filepath.Join(t.TempDir(), "db.sqlite")}
	claudeDesktop = &fakeClaudeDesktopController{}
	claudeDesktopInstalled = func() bool { return true }
	claudeProxyListenAddr = "127.0.0.1:0"
	claudeAccessStateResolver = func(context.Context) (proxy.ClaudeDesktopAccessState, error) {
		return proxy.ClaudeDesktopAccessState{Cloud: proxy.ClaudeDesktopCloudOff}, nil
	}
	claudeLocalModelsResolver = func(context.Context) ([]string, error) { return nil, nil }
	claudeLocalChatModelsResolver = func(context.Context) ([]string, error) { return nil, nil }
	claudeModelsLoader = func(context.Context) ([]proxy.ClaudeDesktopModel, string) {
		return proxy.ClaudeDesktopModelsFromRecommendations([]api.ModelRecommendation{{Model: "gemma4:31b-cloud", RequiredPlan: "pro"}}), "endpoint"
	}
	claudeProxyMu.Lock()
	previousAvailable, previousSource, previousUpdated := claudeAvailableModels, claudeModelSource, claudeCatalogUpdated
	claudeAvailableModels, claudeModelSource, claudeCatalogUpdated = nil, "", time.Time{}
	claudeProxyMu.Unlock()
	t.Cleanup(func() {
		stopClaudeAppProxy()
		_ = appStore.Close()
		appStore, claudeDesktop = previousStore, previousDesktop
		claudeDesktopInstalled, claudeProxyListenAddr = previousInstalled, previousAddr
		claudeAccessStateResolver, claudeLocalModelsResolver, claudeLocalChatModelsResolver = previousAccess, previousLocal, previousChat
		claudeModelsLoader = previousLoader
		claudeProxyMu.Lock()
		claudeAvailableModels, claudeModelSource, claudeCatalogUpdated = previousAvailable, previousSource, previousUpdated
		clearClaudeProxyFailure()
		claudeProxyMu.Unlock()
	})

	err := prepareClaudeDesktopConnection()
	if err == nil || !strings.Contains(err.Error(), "Cloud models are off") {
		t.Fatalf("prepare error = %v, want cloud-off error", err)
	}
	status := getClaudeDesktopConnectionSummary()
	if !status.Used || status.Connected {
		t.Fatalf("failure status = %+v, want used and disconnected so Settings recovery is visible", status)
	}
}
