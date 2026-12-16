package controlloop

import "fmt"

// Tracker checks a sequence of views, the ones handed to one loop at its wakes in order, against
// the rules that span views: each view is valid (View.Validate) and no earlier than the one
// before; a pod's ID is never reused, and the pod stays in the pool and role it was first seen
// in; a role lists its pods oldest first, so a pod seen before is listed in the order it was
// first seen and before every new pod; a metric keeps its kind and unit, under one pod ID or,
// for the gateway and router values, under one pool; a counter never decreases there; and a
// metric's publication instant never goes back. The zero value
// is ready to use. A host's tests run the views it builds through a Tracker, and the conformance
// suite runs the views it scripts through one.
type Tracker struct {
	started bool
	now     int64
	// pods are the pods seen, by ID.
	pods map[string]*trackedPod
	// seq is the number of pods seen.
	seq int
	// metrics are the last value and instant of each metric seen, by its key.
	metrics map[metricKey]Metric
}

type trackedPod struct {
	pool string
	role Role
	seq  int
	// present says the pod was in the last view.
	present bool
}

type trackedMetric struct {
	key metricKey
	m   Metric
}

type metricKey struct {
	scope Scope
	// owner is the pod's ID for a pod's metric and the pool's name for the others.
	owner string
	name  string
}

// Observe checks v, the view handed to the loop at now, against the views observed before it
// and records it. An error names the first breach; a view that breaks a rule is not recorded.
func (t *Tracker) Observe(now int64, v View) error {
	if t.started && now < t.now {
		return fmt.Errorf("controlloop: a view at %d after one at %d", now, t.now)
	}
	if err := v.Validate(now); err != nil {
		return err
	}
	if t.pods == nil {
		t.pods = map[string]*trackedPod{}
		t.metrics = map[metricKey]Metric{}
	}
	// Check everything first, so a view that breaks a rule leaves the record as it was. View.Validate
	// has made every pod ID unique in v.
	seq := t.seq
	newSeq := map[string]int{}
	var metrics []trackedMetric // in view order, so the first breach named is the same every time
	for _, p := range v.Pools {
		for _, g := range p.Roles {
			last := -1
			for _, pod := range g.Pods {
				var s int
				if tp, seen := t.pods[pod.ID]; seen {
					if !tp.present {
						return fmt.Errorf("controlloop: pool %q role %q: pod %q was gone and is listed again; a pod's ID is never reused", p.Name, g.Role, pod.ID)
					}
					if tp.pool != p.Name || tp.role != g.Role {
						return fmt.Errorf("controlloop: pod %q was in pool %q role %q and is listed in pool %q role %q; a pod stays in its pool and role", pod.ID, tp.pool, tp.role, p.Name, g.Role)
					}
					s = tp.seq
				} else {
					s = seq
					seq++
					newSeq[pod.ID] = s
				}
				if s < last {
					return fmt.Errorf("controlloop: pool %q role %q: pod %q is listed after a pod created after it; pods are listed oldest first", p.Name, g.Role, pod.ID)
				}
				last = s
				for _, m := range pod.Metrics {
					metrics = append(metrics, trackedMetric{metricKey{ScopePod, pod.ID, m.Name}, m})
				}
			}
		}
		for _, m := range p.Gateway {
			metrics = append(metrics, trackedMetric{metricKey{ScopeGateway, p.Name, m.Name}, m})
		}
		for _, m := range p.Router {
			metrics = append(metrics, trackedMetric{metricKey{ScopePool, p.Name, m.Name}, m})
		}
	}
	for _, tm := range metrics {
		k, m := tm.key, tm.m
		prev, ok := t.metrics[k]
		if !ok {
			continue
		}
		if m.Published < prev.Published {
			return fmt.Errorf("controlloop: %s %q metric %q was published at %d, before the %d of the view before", k.scope, k.owner, k.name, m.Published, prev.Published)
		}
		// The scope is fixed by the list a metric is in (View.Validate), and the list is part of
		// the key, so only the kind and the unit can change under one key.
		if m.Kind != prev.Kind || m.Unit != prev.Unit {
			return fmt.Errorf("controlloop: %s %q metric %q was a %s in %q and is a %s in %q; a metric keeps its kind and unit", k.scope, k.owner, k.name, prev.Kind, prev.Unit, m.Kind, m.Unit)
		}
		if m.Kind == Counter && m.Value < prev.Value {
			return fmt.Errorf("controlloop: %s %q counter %q went from %v to %v; a counter never decreases", k.scope, k.owner, k.name, prev.Value, m.Value)
		}
	}
	// Record.
	t.started, t.now, t.seq = true, now, seq
	for _, tp := range t.pods {
		tp.present = false
	}
	for _, p := range v.Pools {
		for _, g := range p.Roles {
			for _, pod := range g.Pods {
				if tp, ok := t.pods[pod.ID]; ok {
					tp.present = true
					continue
				}
				t.pods[pod.ID] = &trackedPod{pool: p.Name, role: g.Role, seq: newSeq[pod.ID], present: true}
			}
		}
	}
	for _, tm := range metrics {
		t.metrics[tm.key] = tm.m
	}
	return nil
}
