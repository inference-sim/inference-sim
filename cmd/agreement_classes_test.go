package cmd

import (
	"encoding/json"
	"os"
	"testing"
)

// agreementClassesEnv names a file TestEngineAgreementClasses writes each case's class and cause
// to, by case name, over every case (BLIS_AGREEMENT_FULL=1). internal/ratchetcheck compares the
// base's and the head's code case by case with it. This file only reads what
// contract_engine_agreement_test.go computes, so ratchetcheck can copy it alone into a base that
// predates it and the base is still run and classified by its own code.
const agreementClassesEnv = "BLIS_AGREEMENT_CLASSES"

// agreementClass is one case's class and, for a disagreement, its cause key.
type agreementClass struct {
	Class string `json:"class"`
	Cause string `json:"cause,omitempty"`
}

// TestEngineAgreementClasses writes, under BLIS_AGREEMENT_CLASSES=<file>, each case of one
// engine's space with its class by the agreement test's own rules (classifyAgreement, causeKey).
// Run it for one engine: -run '^TestEngineAgreementClasses$/^<engine>$'.
func TestEngineAgreementClasses(t *testing.T) {
	path := os.Getenv(agreementClassesEnv)
	if path == "" {
		t.Skipf("writes each agreement case's class under %s=<file>", agreementClassesEnv)
	}
	for _, engine := range agreementEngines {
		t.Run(engine, func(t *testing.T) {
			run := agreementOutcomes(t, engine)
			if len(run.selected) != len(run.cases.Cases) {
				t.Fatalf("%s needs every case (BLIS_AGREEMENT_FULL=1)", agreementClassesEnv)
			}
			out := make(map[string]agreementClass, len(run.outcomes))
			for _, r := range run.outcomes {
				v, ok := run.verdicts[r.c.Name]
				c := agreementClass{Class: classifyAgreement(v, ok, r.accepted, r.cause)}
				if c.Class != agreeSame && c.Class != agreeNoVerdict {
					c.Cause = causeKey("refused: " + r.cause)
				}
				out[r.c.Name] = c
			}
			b, err := json.Marshal(out)
			if err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(path, b, 0o644); err != nil {
				t.Fatal(err)
			}
		})
	}
}
