package repocheck

import (
	"archive/zip"
	"bytes"
	"fmt"
	"io"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"

	"golang.org/x/mod/module"
	modzip "golang.org/x/mod/zip"
)

// ModuleZipLimit is SUB-13's bound on the module zip: the Go module proxy refuses a module zip
// whose uncompressed size is above 500 MB, and the design holds the module to 100 MB.
const ModuleZipLimit = 100 << 20

// NestedModules returns every go.mod below repo other than repo's own: a nested module would cut
// its directory out of the single module (SUB-13). Vendored and hidden trees are skipped.
func NestedModules(repo string) ([]string, error) {
	var out []string
	err := filepath.WalkDir(repo, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			if path != repo && (d.Name() == ".git" || d.Name() == "node_modules") {
				return filepath.SkipDir
			}
			return nil
		}
		if d.Name() == "go.mod" && filepath.Dir(path) != repo {
			rel, _ := filepath.Rel(repo, path)
			out = append(out, filepath.ToSlash(rel))
		}
		return nil
	})
	return out, err
}

// ModuleZipSize measures the uncompressed files in the module zip. In a Git checkout the
// index supplies the paths and the working tree supplies the contents, so local edits count
// but untracked files (including ignored build products) cannot affect the result.
func ModuleZipSize(repo, modulePath string) (int64, error) {
	var buf bytes.Buffer
	v := module.Version{Path: modulePath, Version: "v0.0.0"}
	if err := writeModuleZip(&buf, v, repo); err != nil {
		return 0, err
	}
	zr, err := zip.NewReader(bytes.NewReader(buf.Bytes()), int64(buf.Len()))
	if err != nil {
		return 0, err
	}
	var total int64
	for _, f := range zr.File {
		total += int64(f.UncompressedSize64)
	}
	return total, nil
}

func writeModuleZip(w io.Writer, v module.Version, repo string) error {
	// A linked worktree has a .git file. Only an exported tree lacks both forms.
	if _, err := os.Lstat(filepath.Join(repo, ".git")); os.IsNotExist(err) {
		return modzip.CreateFromDir(w, v, repo)
	} else if err != nil {
		return err
	}
	names, err := exec.Command("git", "-C", repo, "ls-files", "-z").Output()
	if err != nil {
		return fmt.Errorf("git ls-files: %w", err)
	}
	root, err := os.OpenRoot(repo)
	if err != nil {
		return err
	}
	defer func() { _ = root.Close() }()
	var files []modzip.File
	for name := range bytes.SplitSeq(names, []byte{0}) {
		if len(name) != 0 {
			files = append(files, trackedFile{root, string(name)})
		}
	}
	return modzip.Create(w, v, files)
}

// trackedFile lets x/mod/zip apply its normal exclusions to the tracked paths.
type trackedFile struct {
	root *os.Root
	name string
}

func (f trackedFile) Path() string                 { return f.name }
func (f trackedFile) Lstat() (fs.FileInfo, error)  { return f.root.Lstat(filepath.FromSlash(f.name)) }
func (f trackedFile) Open() (io.ReadCloser, error) { return f.root.Open(filepath.FromSlash(f.name)) }
