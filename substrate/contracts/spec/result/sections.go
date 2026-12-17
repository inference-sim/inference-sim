package result

// SimulatedSections are the simulated top-level sections r states: the ones a run and its
// replay compare (INV-13), which a plugin's actions can reach, named by their keys in the
// Result (a component report by reports.<component>). The window and the request counts are
// always stated; the metrics, the request rows, the goodput, the breakdowns and each component
// report when r states them. Result v2 replaced metric_defs by registry identifiers, so it is
// not one of them.
func (r *Result) SimulatedSections() []string {
	out := []string{"window"}
	if len(r.Metrics) > 0 {
		out = append(out, "metrics")
	}
	out = append(out, "requests")
	for _, s := range []struct {
		section string
		stated  bool
	}{
		{"request_rows", len(r.RequestRows) > 0}, {"goodput", r.Goodput != nil}, {"breakdowns", r.Breakdowns != nil},
		{"reports.engine", len(r.Reports.Engine) > 0}, {"reports.router", len(r.Reports.Router) > 0},
		{"reports.kernel", len(r.Reports.Kernel) > 0}, {"reports.saturation", len(r.Reports.Saturation) > 0},
	} {
		if s.stated {
			out = append(out, s.section)
		}
	}
	return out
}
