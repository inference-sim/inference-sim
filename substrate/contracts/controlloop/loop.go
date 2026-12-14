package controlloop

import "github.com/inference-sim/inference-sim/substrate/contracts/plugin"

// SeamName is the control-loop seam's name: the first part of every loop instance's ID
// (control_loops/<name>#<position>), after the Deployment's control_loops block that will name
// the loops a run uses (#2826 H5).
const SeamName = "control_loops"

// Loop is what a control loop implements: the instance interface of Seam.
//
//   - Wake is the loop's one call. At now, with view v, it returns its actions and its next wake
//     (Decision). v is read-only: the loop never changes it, and may keep any part of it. An
//     error ends the run with an error naming the loop (#2888 H1).
//   - Status (plugin.Hosted) is what the host reads after every call (#2888 H4). After a wake it
//     reports that wake's decision (StatusOf); at the run's start, before the first wake, it
//     names the loop's first wake, at or after the start, or none. It never names held work.
//   - Settings (plugin.Configured) reports the loop's settings in canonical form, each with its
//     source (#2888 H7).
//   - Finish (plugin.Finisher) is called once, after the run's last event.
type Loop interface {
	plugin.Finisher[Report]
	plugin.Hosted
	plugin.Configured
	Wake(now int64, v View) (Decision, error)
}

// Report is what a loop reports when it is finished. It carries nothing in this version of the
// contract.
type Report struct{}

// Registration is the seam's registration data for a loop (plugin.Registration). It carries
// nothing in this version of the contract.
type Registration struct{}

// Host is what a loop's factory receives from the host at build time (plugin.Build.Host). It
// carries nothing in this version of the contract.
type Host struct{}

// Seam is the control-loop seam's registry. A loop's package registers its factory from its
// initializer, and does nothing else there:
//
//	func init() { controlloop.Seam.Register("hpa", New, controlloop.Registration{}) }
var Seam = plugin.NewSeam[Loop, Report, Registration, Host](SeamName, nil)

func init() { plugin.Declare(Seam) }
