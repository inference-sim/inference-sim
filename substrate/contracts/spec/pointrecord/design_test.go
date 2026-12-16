package pointrecord

import (
	"html"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"testing"
)

// The tests below read design §11.3 and §11.4 from a blis-design checkout, at the version
// design.lock names (X31), and hold the record's lists to them. BLIS_DESIGN names the checkout;
// the design job of .github/workflows/ci.yml sets it. Without it they skip.

// designPage returns the design page at the version design.lock names.
func designPage(t *testing.T) string {
	t.Helper()
	checkout := os.Getenv("BLIS_DESIGN")
	if checkout == "" {
		t.Skip("BLIS_DESIGN is not set to a blis-design checkout; the design job of ci.yml runs this test")
	}
	lock, err := os.ReadFile("../../../../design.lock")
	if err != nil {
		t.Fatal(err)
	}
	v := strings.TrimSpace(string(lock))
	page, err := os.ReadFile(filepath.Join(checkout, "v"+v, "blis-target-design.html"))
	if err != nil {
		t.Fatalf("design version %s: %v", v, err)
	}
	return string(page)
}

// designSection returns the text of the section whose heading has the id, up to the next h2 or h3.
func designSection(t *testing.T, page, id string) string {
	t.Helper()
	start := strings.Index(page, `<h3 id="`+id+`">`)
	if start < 0 {
		t.Fatalf("the design has no section %s", id)
	}
	rest := page[start+1:]
	end := regexp.MustCompile(`<h[23][ >]`).FindStringIndex(rest)
	if end == nil {
		return rest
	}
	return rest[:end[0]]
}

// designG5 is the list of §11.4, the reasons a point is not scored: the code that opens each row
// of its table.
func designG5(t *testing.T) []G5Code {
	t.Helper()
	sec := designSection(t, designPage(t), "s11-4")
	if i := strings.Index(sec, "</table>"); i >= 0 {
		sec = sec[:i]
	}
	var codes []G5Code
	for _, m := range regexp.MustCompile(`<tr><td><code>([a-z_]+)</code>`).FindAllStringSubmatch(sec, -1) {
		codes = append(codes, G5Code(m[1]))
	}
	if len(codes) == 0 {
		t.Fatal("design §11.4 lists no reason (non-vacuity)")
	}
	return codes
}

// g5NotYet are reasons the design lists that the record does not accept yet, each with the issue
// that tracks the change.
var g5NotYet = map[G5Code]string{"blis_refused": "inference-sim/inference-sim#3092"}

// TestTheG5ReasonsAreTheDesignsClosedList holds g5Codes equal to §11.4's list, in both
// directions, so neither a missing reason nor an extra one passes (COV-5).
func TestTheG5ReasonsAreTheDesignsClosedList(t *testing.T) {
	want := map[G5Code]bool{}
	for _, c := range designG5(t) {
		want[c] = true
		_, notYet := g5NotYet[c]
		switch {
		case notYet && c.Valid():
			t.Errorf("%s is accepted; delete it from g5NotYet", c)
		case !notYet && !c.Valid():
			t.Errorf("%s is a reason of design §11.4 and the record refuses it", c)
		}
	}
	var extra []string
	for c := range g5Codes {
		if !want[c] {
			extra = append(extra, string(c))
		}
	}
	for c := range g5NotYet {
		if !want[c] {
			extra = append(extra, string(c)+" (in g5NotYet)")
		}
	}
	sort.Strings(extra)
	if len(extra) > 0 {
		t.Errorf("reasons that design §11.4 does not list: %v", extra)
	}
}

// Each reason is written by a G5 record that validates.
func TestAG5RecordCarriesEachReasonOfTheDesign(t *testing.T) {
	for _, c := range designG5(t) {
		if _, notYet := g5NotYet[c]; notYet {
			continue
		}
		r := valid()
		r.Grade, r.Figures, r.Substitutions = G5, nil, nil
		r.G5Reason = &G5Reason{Code: c, Subject: "x"}
		if p := r.Validate(); !p.OK() {
			t.Errorf("a G5 record with reason %s was refused:\n%s", c, p.Error())
		}
	}
}

// g2Kinds are the kinds that record the conditions of §11.3's G2 row, one per condition, in the
// order the design lists them, each with a phrase its condition contains.
var g2Kinds = []struct {
	kind   SubstitutionKind
	phrase string
}{
	{SubCoefficientMethod, "priced by a coefficient"},
	{SubCoefficientRange, "extrapolated or unidentified"},
	{SubExecutionMode, "execution mode"},
	{SubKernelHash, "kernel hash"},
	{SubValueClass, "value class"},
	{SubEstimated, "estimation rule"},
	{SubLaterRecord, "later record"},
	{SubProfileValue, "substrate profile"},
	{SubResolvedDiffers, "engine’s resolution"},
	{SubInterimStatus, "release plan"},
	{SubClientDifference, "client"},
	{SubRouterDiffers, "router table"},
	{SubUnevaluated, "could not be evaluated"},
}

// designG2 is the list of conditions in §11.3's G2 row, as plain text.
func designG2(t *testing.T) []string {
	t.Helper()
	row := regexp.MustCompile(`(?s)<tr><td><b>G2</b>.*?</tr>`).FindString(designSection(t, designPage(t), "s11-3"))
	ul := regexp.MustCompile(`(?s)<ul>(.*?)</ul>`).FindStringSubmatch(row)
	if ul == nil {
		t.Fatal("design §11.3 has no list of G2 conditions")
	}
	var out []string
	for _, m := range regexp.MustCompile(`(?s)<li>(.*?)</li>`).FindAllStringSubmatch(ul[1], -1) {
		out = append(out, html.UnescapeString(regexp.MustCompile(`<[^>]+>`).ReplaceAllString(m[1], "")))
	}
	return out
}

// TestTheG2KindsAreTheDesignsConditions holds the record's G2 kinds to §11.3's list: one kind
// for each condition, and no G2 kind without a condition. A condition the record cannot name
// cannot be scored, and a G1 is then published for a point that fails it.
func TestTheG2KindsAreTheDesignsConditions(t *testing.T) {
	conditions := designG2(t)
	if len(conditions) != len(g2Kinds) {
		t.Fatalf("design §11.3 lists %d G2 conditions; g2Kinds has %d kinds:\n%s", len(conditions), len(g2Kinds), strings.Join(conditions, "\n"))
	}
	seen := map[SubstitutionKind]bool{}
	for i, k := range g2Kinds {
		if !strings.Contains(conditions[i], k.phrase) {
			t.Errorf("condition %d of design §11.3 does not contain %q, the phrase of kind %s:\n%s", i+1, k.phrase, k.kind, conditions[i])
		}
		if seen[k.kind] {
			t.Errorf("kind %s records two conditions", k.kind)
		}
		seen[k.kind] = true
		if g, ok := substitutionGrade[k.kind]; !ok || g != G2 {
			t.Errorf("kind %s records %q and is not a G2 kind", k.kind, conditions[i])
		}
	}
	var extra []string
	for k, g := range substitutionGrade {
		if !seen[k] && g == G2 {
			extra = append(extra, string(k))
		}
	}
	sort.Strings(extra)
	if len(extra) > 0 {
		t.Errorf("G2 kinds that record no condition of design §11.3: %v", extra)
	}
}
