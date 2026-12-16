// Command invariants renders the files generated from the invariant registry
// (contracts/invariants, design §13.1) and the design version design.lock names, and answers
// the questions the shared pull-request workflows ask of the registry. Run it from the
// repository root.
//
//	go run ./substrate/tools/invariants render -design <blis-design checkout> [-check]
//	    Writes the generated block of each AGENTS.md and the pull-request templates: a link
//	    to the design version followed and the rules no check decides, each linked to its
//	    section (design §13.2, X31). With -check it writes nothing and fails if any file
//	    differs from what it would write.
//	go run ./substrate/tools/invariants cited -body <file>
//	    Print the invariant identifiers the pull-request body cites under its Invariants
//	    heading, and fail if any does not exist (X14).
//	go run ./substrate/tools/invariants questions -repo <name> -changed <file>
//	    Print, as a Markdown checklist, the review questions whose triggers match the
//	    changed paths listed one per line in <file> (design §13.2), each by its rule and its
//	    place among the questions that rule's section asks.
//
// Every subcommand exits 0 on success, 1 when a check fails, and 2 on a usage error.
package main

import (
	"bufio"
	"errors"
	"flag"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path"
	"path/filepath"
	"regexp"
	"sort"
	"strings"

	"github.com/inference-sim/inference-sim/substrate/contracts/invariants"
)

var errCheck = errors.New("check failed")

func main() {
	err := run(os.Args[1:], os.Stdout, os.Stderr)
	switch {
	case err == nil:
	case errors.Is(err, errCheck):
		os.Exit(1)
	default:
		fmt.Fprintln(os.Stderr, "invariants:", err)
		os.Exit(2)
	}
}

func run(args []string, stdout, stderr io.Writer) error {
	if len(args) == 0 {
		return errors.New("usage: invariants render|cited|questions [flags]")
	}
	reg, err := invariants.Embedded()
	if err != nil {
		return err
	}
	fs := flag.NewFlagSet(args[0], flag.ContinueOnError)
	fs.SetOutput(stderr)
	repo := fs.String("repo", "", "repository name")
	check := fs.Bool("check", false, "compare instead of writing")
	root := fs.String("root", ".", "repository root")
	body := fs.String("body", "", "pull-request body file")
	changed := fs.String("changed", "", "file listing changed paths, one per line")
	designDir := fs.String("design", "", "a checkout of blis-design")
	if err := fs.Parse(args[1:]); err != nil {
		return err
	}
	needRepo := func() error {
		for _, r := range invariants.Repositories {
			if r == *repo {
				return nil
			}
		}
		return fmt.Errorf("-repo %q is not a BLIS repository; the repositories are %s", *repo, strings.Join(invariants.Repositories, ", "))
	}
	switch args[0] {
	case "render":
		if *designDir == "" {
			return errors.New("render needs -design, a checkout of blis-design")
		}
		d, err := readDesign(*root, *designDir)
		if err != nil {
			return err
		}
		return render(reg, d, *root, *check, stderr)
	case "cited":
		return cited(reg, *body, stdout, stderr)
	case "questions":
		if err := needRepo(); err != nil {
			return err
		}
		return questions(reg, *repo, *changed, stdout)
	}
	return fmt.Errorf("unknown subcommand %q", args[0])
}

// outputs returns every file render writes, by path from the repository root: each AGENTS.md
// and pull-request template under root, each of which must have a generated block, and each page
// for agents (X26: CLAUDE.md, every AGENTS.md, .claude/skills and .github/agent-prompts), whose
// rule links are generated from the design version followed (X31). It skips directories whose
// name starts with a dot, except .github and .claude/skills, so a checkout of blis-design or a
// worktree inside root is not read.
func outputs(reg *invariants.Registry, d design, root string) (map[string]string, error) {
	out := map[string]string{}
	blocks := 0
	home := isHome(root)
	err := filepath.WalkDir(root, func(p string, e fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		rel, err := filepath.Rel(root, p)
		if err != nil {
			return err
		}
		rel = filepath.ToSlash(rel)
		if e.IsDir() {
			if p != root && strings.HasPrefix(e.Name(), ".") && e.Name() != ".github" && rel != ".claude" {
				return filepath.SkipDir
			}
			if strings.HasPrefix(rel, ".claude/") && rel != ".claude/skills" && !strings.HasPrefix(rel, ".claude/skills/") {
				return filepath.SkipDir
			}
			return nil
		}
		var renderer func(*invariants.Registry, design, string, bool) (string, error)
		switch e.Name() {
		case agentsName:
			renderer = renderAgents
		case templateName:
			renderer = renderTemplate
		}
		page := agentPage(rel)
		if renderer == nil && !page {
			return nil
		}
		raw, err := os.ReadFile(p)
		if err != nil {
			return err
		}
		text := string(raw)
		if renderer != nil {
			repo, ok := blockRepo(text)
			if !ok {
				// Every AGENTS.md and template holds the block (design §13.2), so a deleted block or
				// a changed marker fails rather than drops out of the check.
				return fmt.Errorf("%s: no generated block; add the markers %q and %q", rel, beginMarker("<repository>", home), endMarker)
			}
			if !knownRepo(repo) {
				return fmt.Errorf("%s: the generated block names %q, not a BLIS repository; the repositories are %s", rel, repo, strings.Join(invariants.Repositories, ", "))
			}
			block, err := renderer(reg, d, repo, home)
			if err != nil {
				return fmt.Errorf("%s: %w", rel, err)
			}
			if text, err = splice(text, block); err != nil {
				return fmt.Errorf("%s: %w", rel, err)
			}
			blocks++
		}
		if page {
			if text, err = d.relink(text); err != nil {
				return fmt.Errorf("%s: %w", rel, err)
			}
		}
		out[rel] = text
		return nil
	})
	if err != nil {
		return nil, err
	}
	if blocks == 0 {
		return nil, fmt.Errorf("no %s or %s under %s has a generated block", agentsName, templateName, root)
	}
	return out, nil
}

// agentPage reports whether a file, by path from the repository root, is a page for agents
// (X26) whose rule links render generates.
func agentPage(rel string) bool {
	name := path.Base(rel)
	switch {
	case name == agentsName || rel == "CLAUDE.md":
		return true
	case strings.HasSuffix(rel, ".md") && (strings.HasPrefix(rel, ".claude/skills/") || strings.HasPrefix(rel, ".github/agent-prompts/")):
		return true
	}
	return false
}

func knownRepo(repo string) bool {
	for _, r := range invariants.Repositories {
		if r == repo {
			return true
		}
	}
	return false
}

// isHome reports whether root is inference-sim's own tree: the one that holds the registry.
func isHome(root string) bool {
	st, err := os.Stat(filepath.Join(root, registryDir))
	return err == nil && st.IsDir()
}

func render(reg *invariants.Registry, d design, root string, check bool, stderr io.Writer) error {
	if err := sameRules(reg, d); err != nil {
		return err
	}
	out, err := outputs(reg, d, root)
	if err != nil {
		return err
	}
	paths := make([]string, 0, len(out))
	for p := range out {
		paths = append(paths, p)
	}
	sort.Strings(paths)
	stale := false
	for _, p := range paths {
		full := filepath.Join(root, p)
		if check {
			got, err := os.ReadFile(full)
			if err != nil {
				return err
			}
			if string(got) != out[p] {
				_, _ = fmt.Fprintf(stderr, "%s does not match the registry and the design; run %s render -design <blis-design checkout>\n", p, tool(isHome(root)))
				stale = true
			}
			continue
		}
		if got, err := os.ReadFile(full); err == nil && string(got) == out[p] {
			continue
		}
		if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
			return err
		}
		if err := os.WriteFile(full, []byte(out[p]), 0o644); err != nil {
			return err
		}
	}
	if stale {
		return errCheck
	}
	return nil
}

// citedID matches an identifier-shaped token, a trigger outcome (T-A1) included.
var citedID = regexp.MustCompile(`\b(?:T-[A-Z]\d+|X\d+|D\d+|[A-Z]{3}-\d+)\b`)

// invariantsSection returns the text under the body's "## Invariants" heading.
func invariantsSection(body string) (string, bool) {
	var b strings.Builder
	in, found := false, false
	sc := bufio.NewScanner(strings.NewReader(body))
	sc.Buffer(make([]byte, 0, 1<<16), 1<<20)
	for sc.Scan() {
		line := sc.Text()
		if strings.HasPrefix(line, "## ") {
			in = strings.EqualFold(strings.TrimSpace(strings.TrimPrefix(line, "## ")), "Invariants")
			found = found || in
			continue
		}
		if in {
			b.WriteString(line + "\n")
		}
	}
	return stripComments(b.String()), found
}

var htmlComment = regexp.MustCompile(`(?s)<!--.*?-->`)

func stripComments(s string) string { return htmlComment.ReplaceAllString(s, "") }

func cited(reg *invariants.Registry, bodyPath string, stdout, stderr io.Writer) error {
	if bodyPath == "" {
		return fmt.Errorf("cited needs -body")
	}
	raw, err := os.ReadFile(bodyPath)
	if err != nil {
		return err
	}
	sec, ok := invariantsSection(string(raw))
	if !ok {
		_, _ = fmt.Fprintln(stderr, "the pull-request body has no \"## Invariants\" section (X14)")
		return errCheck
	}
	ids := citedID.FindAllString(sec, -1)
	seen := map[string]bool{}
	bad := false
	for _, id := range ids {
		if seen[id] {
			continue
		}
		seen[id] = true
		inv, ok := reg.Get(id)
		if !ok {
			_, _ = fmt.Fprintf(stderr, "%s is cited but is not in the invariant registry (X14)\n", id)
			bad = true
			continue
		}
		_, _ = fmt.Fprintf(stdout, "%s\t%s\n", id, inv.Status)
	}
	if len(seen) == 0 {
		_, _ = fmt.Fprintln(stderr, "the Invariants section cites no identifier (X14)")
		bad = true
	}
	if bad {
		return errCheck
	}
	return nil
}

func questions(reg *invariants.Registry, repo, changedPath string, stdout io.Writer) error {
	if changedPath == "" {
		return fmt.Errorf("questions needs -changed")
	}
	raw, err := os.ReadFile(changedPath)
	if err != nil {
		return err
	}
	var paths []string
	for _, l := range strings.Split(string(raw), "\n") {
		if l = strings.TrimSpace(l); l != "" {
			paths = append(paths, l)
		}
	}
	for _, q := range reg.Questions(repo) {
		var hit []string
		for _, p := range paths {
			if q.AppliesWhen.Matches(repo, p) {
				hit = append(hit, p)
			}
		}
		if len(hit) == 0 {
			continue
		}
		more := ""
		if len(hit) > 3 {
			more = fmt.Sprintf(" and %d more", len(hit)-3)
			hit = hit[:3]
		}
		_, _ = fmt.Fprintf(stdout, "- [ ] **%s** %s's review question %d in the design (changed: `%s`%s) Answer: \n", q.ID, q.ID, q.N, strings.Join(hit, "`, `"), more)
	}
	return nil
}
