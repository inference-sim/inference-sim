package engine

// ClassTimed is implemented by an engine that can state where a step's time goes, by kernel class (design section 9.5, VAL-16): StepClassNanos(b) is the time each class adds to the
// step of batch b, in nanoseconds, keyed by the class's name (the cost model's kernel.Class values, with the uncovered host time as one of them). The entries sum to the step's price up
// to the nanosecond each is rounded to. A simulator that finds it records, for each step it executes, the step's class times against the step's phase, and reports each class's share of
// the executed steps' time. An engine that does not implement it reports none. It is a pure function of b, like StepTime, and a step the engine prices without executing it is never
// asked for.
type ClassTimed interface {
	StepClassNanos(b Batch) map[string]int64
}

// ClassPriced is implemented by an engine that prices a step and states its class times from the one estimate: StepTimeClasses(b) is the step's price (what StepTime(b) returns) and the
// time each class adds to it (what StepClassNanos(b) returns), so a simulator that needs both asks the cost model once. It is a pure function of b. The class times are nil when the engine
// states none.
type ClassPriced interface {
	StepTimeClasses(b Batch) (Duration, map[string]int64)
}
