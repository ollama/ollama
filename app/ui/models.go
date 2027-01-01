//go:build windows || darwin

package ui

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/url"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/app/catalog"
	"github.com/ollama/ollama/app/server"
	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/internal/modelref"
	"github.com/ollama/ollama/manifest"
	modelname "github.com/ollama/ollama/types/model"
)

// ModelList is the model menu: what runs on this computer, what it can
// download, and what runs in the cloud, placed by what this computer can
// run.
type ModelList struct {
	Models []catalog.Model `json:"models"`
}

// catalog is what there is to pick from here. With cloud off, that's at least the
// smallest model, though this computer may not have room for it.
func (s *Server) catalog(ctx context.Context) (catalog.Catalog, error) {
	list, err := s.Client.List(ctx)
	if err != nil {
		return catalog.Catalog{}, err
	}
	room := s.room(ctx)
	c := catalog.New(list.Models, room)
	if off, _, _ := s.Store.CloudStatus(); off && !slices.ContainsFunc(c.All(), func(m catalog.Model) bool { return !m.Cloud }) {
		room.Bytes = catalog.Smallest
		c = catalog.New(list.Models, room)
	}
	return c, nil
}

// logged is what Ollama logs about this computer as it starts.
var logged = server.GetInferenceInfo

// room is what this computer has to run models with, or unknown until Ollama
// has logged it. Then it stays the same.
func (s *Server) room(ctx context.Context) catalog.Room {
	if r := s.fits.Load(); r != nil {
		return *r
	}
	ctx, cancel := context.WithTimeout(ctx, 500*time.Millisecond)
	defer cancel()
	info, err := logged(ctx)
	if err != nil {
		return catalog.Room{}
	}
	r := roomOf(info.Computes)
	s.fits.Store(&r)
	return r
}

func roomOf(computes []server.InferenceCompute) (r catalog.Room) {
	units := map[string]float64{"MiB": format.MebiByte, "GiB": format.GibiByte}
	for _, c := range computes {
		var n float64
		var unit string
		fmt.Sscan(c.VRAM, &n, &unit)
		r.Bytes += uint64(n * units[unit])
		r.CPU = c.Library == "cpu"
	}
	if r.CPU {
		r.Bytes = r.Bytes / 4 * 3
	}
	return r
}

func (s *Server) models(ctx context.Context) (ModelList, error) {
	c, err := s.catalog(ctx)
	if err != nil {
		return ModelList{}, err
	}
	all := c.All()
	if all == nil {
		all = []catalog.Model{}
	}
	// The model in use is listed even if it isn't here, and so are those
	// downloading.
	use := []string{strings.TrimSuffix(s.saved().Model, ":local")}
	s.mu.Lock()
	sizes := map[string]int64{}
	for name, p := range s.pulls {
		use = append(use, name)
		sizes[name] = p.size
	}
	s.mu.Unlock()
	slices.Sort(use[1:])
	for _, name := range use {
		if name == "" || slices.ContainsFunc(all, func(m catalog.Model) bool { return m.Name == catalog.Short(name) }) {
			continue
		}
		m, ok := c.Find(name)
		if !ok {
			m = catalog.Model{Name: catalog.Short(name), Label: catalog.Label(name), Cloud: catalog.IsCloud(name), Size: sizes[name]}
			// One that's here and still not listed can't chat.
			if !m.Cloud && s.has(ctx, name) {
				continue
			}
		}
		all = append(all, m)
	}
	return ModelList{Models: all}, nil
}

// modelsHere are the models downloaded to this computer, the biggest first, with
// those that can't chat, such as for embeddings, which take room too. One with
// several names is there once, by its longest.
func (s *Server) modelsHere(ctx context.Context) ([]catalog.Model, error) {
	list, err := s.Client.List(ctx)
	if err != nil {
		return nil, err
	}
	all := []catalog.Model{}
	at := map[string]int{}
	slices.SortStableFunc(list.Models, func(a, b api.ListModelResponse) int {
		return cmp.Or(cmp.Compare(b.Size, a.Size), cmp.Compare(len(catalog.Short(b.Name)), len(catalog.Short(a.Name))))
	})
	for _, m := range list.Models {
		name := catalog.Short(m.Name)
		if m.RemoteHost != "" || catalog.IsCloud(name) {
			continue
		}
		if i, ok := at[m.Digest]; ok && m.Digest != "" {
			all[i].Also = append(all[i].Also, name)
			continue
		}
		at[m.Digest] = len(all)
		all = append(all, catalog.Model{Name: name, Label: name, Installed: true, Size: m.Size})
	}
	return all, nil
}

// has says a model is here, unless Ollama says it isn't.
func (s *Server) has(ctx context.Context, name string) bool {
	_, err := s.Client.Show(ctx, &api.ShowRequest{Model: name})
	return !notHere(err)
}

// copied is what comes before a model's name when it's copied from
// ollama.com.
var copied = regexp.MustCompile(`^(ollama (run|pull) )?(https://)?(ollama\.com/)?`)

// lookUp lists the local model first unless the person asked for the cloud.
// A :local request never falls back to the cloud, even when the model is big.
func (s *Server) lookUp(ctx context.Context, text string) ([]catalog.Model, error) {
	found := []catalog.Model{}
	ref, err := modelref.ParseRef(copied.ReplaceAllString(strings.TrimSpace(text), ""))
	if err != nil {
		return found, nil
	}
	n := modelname.ParseName(ref.Base)
	if !n.IsValid() {
		return found, nil
	}
	ctx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()

	name := catalog.Short(n.DisplayShortest())
	if ref.Source == modelref.ModelSourceLocal {
		// A local name needn't exist in the registry. Keep :local so the
		// server won't follow a remote alias even if it changes later.
		local := catalog.Model{Name: name + ":local", Label: name}
		if c, err := s.catalog(ctx); err == nil {
			if m, ok := c.Find(name); ok && m.Installed {
				if m.Cloud {
					return found, nil
				}
				local.Installed, local.Size = true, m.Size
				return []catalog.Model{local}, nil
			}
		}
		size, err := download(ctx, n)
		if err != nil || size == 0 {
			return found, err
		}
		local.Size = size
		return []catalog.Model{local}, nil
	}
	cloud := make(chan bool, 1)
	cloudName, _, _ := modelref.NormalizePullName(name + ":cloud")
	go func() {
		off, _, _ := s.Store.CloudStatus()
		if off || n.Host != ollamaHost {
			cloud <- false
			return
		}
		resp, err := askManifest(ctx, http.MethodHead, modelname.ParseName(cloudName), manifest.MediaTypeManifest)
		if err == nil {
			resp.Body.Close()
		}
		cloud <- err == nil && resp.StatusCode == http.StatusOK
	}()

	size, err := download(ctx, n)
	if <-cloud {
		found = append(found, catalog.Model{Name: cloudName, Label: catalog.Label(cloudName), Cloud: true})
	} else if err != nil {
		return nil, err
	}
	if size > 0 {
		m := catalog.Model{Name: name, Label: name, Size: size}
		if ref.Source == modelref.ModelSourceCloud {
			found = append(found, m)
		} else {
			found = slices.Insert(found, 0, m)
		}
	}
	return found, nil
}

// downloadSize is how big a model's download is, or 0 if it isn't known.
func downloadSize(name string) int64 {
	if size := catalog.Download(catalog.Short(name)); size > 0 {
		return size
	}
	n := modelname.ParseName(name)
	if !n.IsValid() || catalog.IsCloud(name) {
		return 0
	}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	size, _ := download(ctx, n)
	return size
}

// download is how big a model to download is, or 0 if there isn't one by that
// name, or it says it can't chat.
func download(ctx context.Context, n modelname.Name) (int64, error) {
	resp, err := readManifest(ctx, n)
	if err != nil {
		return 0, fmt.Errorf("couldn't reach %s", strings.Replace(n.Host, ollamaHost, "ollama.com", 1))
	}
	defer resp.Body.Close()
	var m manifest.Manifest
	if resp.StatusCode != http.StatusOK || json.NewDecoder(resp.Body).Decode(&m) != nil {
		return 0, nil
	}
	var size int64
	for _, l := range m.Layers {
		size += l.Size
	}
	var config struct {
		Capabilities []modelname.Capability `json:"capabilities"`
	}
	if resp, err := askRegistry(ctx, http.MethodGet, n, "blobs/"+m.Config.Digest, ""); err == nil {
		defer resp.Body.Close()
		_ = json.NewDecoder(resp.Body).Decode(&config)
	}
	if len(config.Capabilities) > 0 && !slices.Contains(config.Capabilities, modelname.CapabilityCompletion) {
		return 0, nil
	}
	return size, nil
}

// ollamaHost is the host of the models on ollama.com.
const ollamaHost = "registry.ollama.ai"

// readManifest reads what a model is made of. Reading it by its name is how a
// pull starts on ollama.com, so it's read by its digest there.
func readManifest(ctx context.Context, n modelname.Name) (*http.Response, error) {
	if n.Host != ollamaHost {
		return askManifest(ctx, http.MethodGet, n, manifest.MediaTypeManifest)
	}
	resp, err := askManifest(ctx, http.MethodHead, n, manifest.MediaTypeManifest)
	if err != nil || resp.StatusCode != http.StatusOK {
		return resp, err
	}
	resp.Body.Close()
	return askRegistry(ctx, http.MethodGet, n, "blobs/sha256:"+resp.Header.Get("ollama-content-digest"), "")
}

func askManifest(ctx context.Context, method string, n modelname.Name, accept string) (*http.Response, error) {
	return askRegistry(ctx, method, n, "manifests/"+n.Tag, accept)
}

// askRegistry asks where a model is kept for a part of it.
func askRegistry(ctx context.Context, method string, n modelname.Name, part, accept string) (*http.Response, error) {
	home := "https://" + n.Host
	if n.Host == ollamaHost {
		home = OllamaDotCom
	}
	req, err := http.NewRequestWithContext(ctx, method, home+"/v2/"+n.DisplayNamespaceModel()+"/"+part, nil)
	if err != nil {
		return nil, err
	}
	if accept != "" {
		req.Header.Set("Accept", accept)
	}
	return web.Do(req)
}

// Efforts are how hard a model can think: off, on, or its levels; and how
// hard it thinks unless told, when Ollama says.
type Efforts struct {
	Levels  []string `json:"levels"`
	Default string   `json:"default,omitempty"`
	// Auto says Auto works with the model.
	Auto bool `json:"auto,omitempty"`
}

// choice keeps the chat's selection when supported. The previous app
// saved its thinking switch independently of the level for other models.
func (e Efforts) choice(level string, enabled bool) string {
	if slices.Contains(e.Levels, level) {
		return level
	}
	if slices.Contains(e.Levels, "on") && slices.Contains(e.Levels, "off") {
		return effort(enabled)
	}
	return ""
}

// efforts lists how hard a model can think, from what Ollama says about
// it.
func efforts(ctx context.Context, client *api.Client, model string) Efforts {
	show, err := client.Show(ctx, &api.ShowRequest{Model: model})
	if err != nil {
		return Efforts{Levels: []string{"off", "low", "medium", "high"}}
	}
	return offered(show)
}

func offered(show *api.ShowResponse) Efforts {
	if !slices.Contains(show.Capabilities, "thinking") {
		return Efforts{Levels: []string{"off"}, Default: "off"}
	}
	var levels []string
	var def string
	if show.Thinking != nil {
		for _, v := range show.Thinking.Values {
			if e := effort(v); e != "" && !slices.Contains(levels, e) {
				levels = append(levels, e)
			}
		}
		def = effort(show.Thinking.Default)
	}
	if slices.ContainsFunc(levels, func(e string) bool { return e != "off" && e != "on" }) {
		levels = slices.DeleteFunc(levels, func(e string) bool { return e == "on" })
	}
	if len(levels) == 0 {
		return Efforts{Levels: []string{"off", "low", "medium", "high"}}
	}
	if !slices.Contains(levels, def) {
		def = ""
	}
	return Efforts{Levels: levels, Default: def}
}

// effort is one of Ollama's thinking values as an effort: off, on, or a
// level.
func effort(v any) string {
	switch v := v.(type) {
	case bool:
		return map[bool]string{false: "off", true: "on"}[v]
	case string:
		if v == "none" {
			return "off"
		}
		return v
	}
	return ""
}

// Account says whether this computer is signed in to ollama.com, and
// where to sign in if not. Avatar is the person's picture on ollama.com,
// if they have one.
type Account struct {
	SignedIn  bool   `json:"signedIn"`
	Name      string `json:"name,omitempty"`
	Email     string `json:"email,omitempty"`
	Plan      string `json:"plan,omitempty"`
	Avatar    string `json:"avatar,omitempty"`
	SigninURL string `json:"signinUrl,omitempty"`
}

func account(ctx context.Context, client *api.Client) Account {
	ctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	u, err := client.Whoami(ctx)
	if err == nil && u != nil && u.Name != "" {
		return Account{SignedIn: true, Name: u.Name, Email: u.Email, Plan: u.Plan, Avatar: avatar(u.AvatarURL)}
	}
	var auth api.AuthorizationError
	if errors.As(err, &auth) && fromOllama(auth.SigninURL) {
		return Account{SigninURL: auth.SigninURL}
	}
	return Account{}
}

// fromOllama says a link the server gave goes to ollama.com, as the page
// opens it in the browser to sign in.
func fromOllama(link string) bool {
	u, err := url.Parse(link)
	home, _ := url.Parse(OllamaDotCom)
	return err == nil && home != nil && u.Scheme == home.Scheme && u.Host == home.Host
}

// avatar is the address of a picture ollama.com names, which may be a path
// on ollama.com.
func avatar(url string) string {
	switch {
	case url == "":
		return ""
	case strings.HasPrefix(url, "https://"), strings.HasPrefix(url, "http://"):
		return url
	}
	return OllamaDotCom + "/" + strings.TrimPrefix(url, "/")
}

// newer says if ollama.com has a newer version of a model than the one this
// computer has. Cloud models, and models from other places, are never newer.
//
// It asks the server for what's installed instead of reading manifests from
// disk, as the server may use a different models folder than the app. A model
// the server doesn't report is not newer.
func newer(ctx context.Context, client *api.Client, name string) bool {
	n := modelname.ParseName(name)
	if !n.IsValid() || catalog.IsCloud(name) || n.Host != ollamaHost {
		return false
	}
	ctx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	// Manifest lists, so the digest is of what a pull keeps.
	resp, err := askManifest(ctx, http.MethodHead, n, manifest.MediaTypeManifestList+", "+manifest.MediaTypeManifest)
	if err != nil {
		return false
	}
	resp.Body.Close()
	digest := resp.Header.Get("ollama-content-digest")
	if resp.StatusCode != http.StatusOK || digest == "" {
		return false
	}
	pushed, _ := strconv.ParseInt(resp.Header.Get("ollama-push-time"), 10, 64)

	local, err := client.List(ctx)
	if err != nil {
		return false
	}
	for _, m := range local.Models {
		if modelname.ParseName(m.Model).EqualFold(n) {
			// For a manifest list the server reports the child's digest, which
			// doesn't match the registry's, so the date is checked too.
			return m.Digest != digest && (pushed == 0 || m.ModifiedAt.Unix() < pushed)
		}
	}
	return false
}
