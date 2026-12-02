package cmd

import (
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"

	"github.com/spf13/cobra"
)

// `blis front fit` (design §15.4) refits the decision stage's artifact on an operator's measured
// runs. The writer is the Python tool substrate/tools/frontfit/frontfit.py: it fits XGBoost
// models, which this module does not do (the evaluator in substrate/decision only reads them), and
// it is the same code that writes the shipped artifact, so the same rows give the same models.
// This command finds the tool and runs it with the arguments it was given; the tool's own --help
// lists them.

// frontFitTool is the tool's path from the root of a checkout.
const frontFitTool = "substrate/tools/frontfit/frontfit.py"

var frontFitCmd = &cobra.Command{
	Use:   "fit --measured DIR --simulated DIR --roles FILE --out DIR [flags]",
	Short: "Refit the decision stage's artifact on measured runs, graded on held-out units",
	Long: "Fit a DecisionArtifact (schema version 3: a simulator model and a fallback model for each of the four fronts, the certification bounds, " +
		"the 28 pair features and the monotone constraints) on the Result documents of measured runs, and write it to --out " +
		"for `blis front --artifact`. The fit reads only rows the operator marks fit, select or validate (DEC-2); it is graded on held-out " +
		"model-chip groups before anything is written, and the grades are in artifact.json (DEC-5). " +
		"--base POINTER adds the shipped training data by pointer and digest. Every flag is the tool's; run `blis front fit --help` for them. " +
		"The tool is found at $BLIS_FRONTFIT, or at " + frontFitTool + " in this checkout; it needs python3 with numpy and xgboost (the versions in " +
		"substrate/tools/frontfit/requirements.txt), named by $BLIS_FRONTFIT_PYTHON when it is not python3 on the path.",
	DisableFlagParsing: true,
	SilenceUsage:       true,
	RunE: func(cmd *cobra.Command, args []string) error {
		return runFrontFit(cmd.OutOrStdout(), cmd.ErrOrStderr(), args)
	},
}

func init() { frontCmd.AddCommand(frontFitCmd) }

// findFrontFitTool returns the tool's path: $BLIS_FRONTFIT, else the first checkout above the working
// directory or the executable that holds it.
func findFrontFitTool() (string, error) {
	if p := os.Getenv("BLIS_FRONTFIT"); p != "" {
		if _, err := os.Stat(p); err != nil {
			return "", fmt.Errorf("BLIS_FRONTFIT=%s: %w", p, err)
		}
		return p, nil
	}
	var starts []string
	if wd, err := os.Getwd(); err == nil {
		starts = append(starts, wd)
	}
	if ex, err := os.Executable(); err == nil {
		starts = append(starts, filepath.Dir(ex))
	}
	for _, d := range starts {
		for ; ; d = filepath.Dir(d) {
			p := filepath.Join(d, filepath.FromSlash(frontFitTool))
			if _, err := os.Stat(p); err == nil {
				return p, nil
			}
			if filepath.Dir(d) == d {
				break
			}
		}
	}
	return "", fmt.Errorf("front fit: %s is not under the working directory or the executable; run from a checkout or set BLIS_FRONTFIT to the tool", frontFitTool)
}

func runFrontFit(stdout, stderr io.Writer, args []string) error {
	tool, err := findFrontFitTool()
	if err != nil {
		return err
	}
	python := os.Getenv("BLIS_FRONTFIT_PYTHON")
	if python == "" {
		python = "python3"
	}
	c := exec.Command(python, append([]string{"-I", tool}, args...)...)
	c.Stdout, c.Stderr = stdout, stderr
	if err := c.Run(); err != nil {
		var ee *exec.ExitError
		if errors.As(err, &ee) {
			return fmt.Errorf("front fit: the tool exited with status %d", ee.ExitCode())
		}
		return fmt.Errorf("front fit: running %s: %w", python, err)
	}
	return nil
}
