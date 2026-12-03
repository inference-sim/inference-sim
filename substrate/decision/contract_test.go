package decision

import (
	"reflect"
	"strings"
	"testing"
)

// DEC-4 (design 15.3): no identifier of a model, a chip or a data source is an input of the stage. A property of the model or chip
// (its size, its memory bandwidth, its peak rate) is: the stage reads what a case is, never which one it is.

// identifierWords are the words of a feature name that would name a model, a chip or a data source.
var identifierWords = []string{"src", "source", "dataset", "corpus", "origin", "id", "name", "model", "chip", "gpu", "hardware", "hw", "vendor", "provenance"}

func TestNoFeatureNamesAModelAChipOrADataSource(t *testing.T) {
	for _, list := range [][]string{PairFeatureNames, StageFeatureNames} {
		for _, n := range list {
			for _, tok := range strings.FieldsFunc(strings.ToLower(n), func(r rune) bool { return r == '_' }) {
				for _, w := range identifierWords {
					if tok == w {
						t.Errorf("feature %q has the word %q: no identifier of a model, chip or data source is an input (DEC-4)", n, w)
					}
				}
			}
		}
	}
}

// What a Point can carry is the contract: the simulator's predictions, the configuration, the case's measurable properties. A field added
// to it must be listed here, which is where a reviewer sees whether it identifies a model, chip or source.
func TestAPointCarriesNoIdentifierOtherThanItsLabel(t *testing.T) {
	allowed := map[string]bool{"ID": true, /* names the point in the output; no feature reads it */
		"LogX": true, "LogI": true, "LogT": true, "Kind": true, "TP": true, "EP": true, "DP": true, "GPUs": true, "PD": true, "Spec": true,
		"Seqs": true, "Btok": true, "PDFrac": true, "LConc": true, "MTot": true, "MAct": true, "CHBM": true, "CBW": true, "CFP8": true,
		"Engine": true, "LISL": true, "LOSL": true}
	typ := reflect.TypeOf(Point{})
	for i := 0; i < typ.NumField(); i++ {
		if n := typ.Field(i).Name; !allowed[n] {
			t.Errorf("Point has the field %s, which this test does not list: say whether it identifies a model, chip or data source", n)
		}
	}
	for _, f := range []string{"Src", "Source", "Model", "Chip", "Hardware", "Dataset"} {
		if _, ok := typ.FieldByName(f); ok {
			t.Errorf("Point has the field %s", f)
		}
	}
}

// No feature takes anything that tells two points apart other than the numbers above: two points that differ only in their label (and in which
// model, chip or source they came from, which a Point does not record) give every feature the same value.
func TestNoFeatureReadsAPointsLabel(t *testing.T) {
	_, pts := loadFeatureFixture(t)
	a, b := pts[0], pts[1]
	want, err := PairFeatures(StageFeatureNames, a, b)
	if err != nil {
		t.Fatal(err)
	}
	a.ID, b.ID = "another label", "and another"
	got, _ := PairFeatures(StageFeatureNames, a, b)
	for i := range want {
		if (want[i] == want[i]) && got[i] != want[i] {
			t.Errorf("feature %s reads the point's label", StageFeatureNames[i])
		}
	}
}

// A feature that is not one of the stage's is refused wherever it appears, and so is an artifact that lists one: a data-source code,
// or any identifier of a model or chip, cannot be put back by writing it in artifact.json.
func TestAnArtifactThatListsASourceModelOrChipIdentifierIsRefused(t *testing.T) {
	for _, name := range []string{"src", "source", "data_source", "model_id", "chip_id", "model", "chip", "hardware"} {
		dir, doc := copyArtifact(t)
		doc["features"] = append(doc["features"].([]any), name)
		writeArtifact(t, dir, doc)
		if _, _, err := LoadStage(dir, DefaultEpsilon); err == nil || !strings.Contains(err.Error(), `"`+name+`"`) {
			t.Errorf("an artifact listing %q: got %v", name, err)
		}
		if _, err := PairFeatures([]string{name}, Point{}, Point{}); err == nil {
			t.Errorf("PairFeatures accepted %q", name)
		}
	}
}

// The shipped artifact lists none of them either, and lists exactly the stage's pair features.
func TestTheShippedArtifactListsOnlyThePairFeatures(t *testing.T) {
	_, a, err := LoadShipped(DefaultEpsilon)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(a.Features, PairFeatureNames) {
		t.Errorf("the shipped artifact's features are %v, the stage's pair features %v", a.Features, PairFeatureNames)
	}
}
