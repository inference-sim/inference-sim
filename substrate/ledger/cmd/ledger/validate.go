package main

import (
	"fmt"
	"io"
	"path/filepath"

	"github.com/inference-sim/inference-sim/substrate/validate/steward"
)

// cmdValidate is a steward's offline check of its stewardship record and measurement spaces
// (LIF-8, D12): the check validate-catalog runs in CI, on the catalog of a checkout, with the
// same lines. It needs no secret and no network. With FILEs, only those files' lines print.
func cmdValidate(args []string, stdout io.Writer) error {
	fs := flags("validate")
	require := fs.String("require", "", "a RequiredConfigurations file: what each measurement space must cover")
	members := fs.String("members", "", "a TeamMembership file: who acts for each steward's team")
	base := fs.String("base", "", "the catalog at the merge base: only spaces new against it have their approver judged")
	if err := fs.Parse(args); err != nil || fs.NArg() < 1 {
		return usageError{"usage: ledger validate [-require FILE] [-members FILE] [-base DIR] CATALOG [FILE...]"}
	}
	root := fs.Arg(0)
	in, err := steward.LoadInputs(*require, *members)
	if err != nil {
		return err
	}
	in.Base = *base
	files, err := steward.Check(root, in)
	if err != nil {
		return err
	}
	want := map[string]bool{}
	for _, p := range fs.Args()[1:] {
		rel, err := filepath.Rel(root, p)
		if err != nil {
			return err
		}
		want[filepath.ToSlash(rel)] = true
	}
	named := len(want) > 0
	checked, refused := 0, 0
	for _, f := range files {
		if named && !want[f.Rel] {
			continue
		}
		delete(want, f.Rel)
		checked++
		for _, l := range f.Lines() {
			_, _ = fmt.Fprintln(stdout, l)
		}
		if !f.OK() {
			refused++
		}
	}
	if len(want) > 0 {
		return fmt.Errorf("%s is not a file under %s or %s of %s", sortedKeys(want)[0], steward.RecordsDir, steward.SpacesDir, root)
	}
	if refused > 0 {
		return fmt.Errorf("%d of %d stewardship file(s) refused", refused, checked)
	}
	_, _ = fmt.Fprintf(stdout, "%d stewardship file(s) validate\n", checked)
	return nil
}
