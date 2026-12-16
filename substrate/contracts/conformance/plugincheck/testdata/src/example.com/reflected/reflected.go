package reflected // want package:"[)] checked[}]"

// reflected converts to an interface values whose types have no methods that reach a refused
// use, but whose fields, elements, keys and pointees do: fmt, encoding/json and text/template
// call those methods through reflection (inference-sim/inference-sim#3101).

import (
	"encoding/json"
	"fmt"

	"example.com/reflectdep"
)

// N refers to itself, so the walk over its fields must stop at the cycle.
type N struct {
	Next *N
	X    reflectdep.Stamp
}

func Field() string { // want Field:"reaches .*time.Now"
	return fmt.Sprint(struct{ X reflectdep.Stamp }{}) // want `dependency: converting struct\{X example.com/reflectdep.Stamp\} to an interface lets reflection call the methods of example.com/reflectdep.Stamp, field X of struct\{X example.com/reflectdep.Stamp\}, and .*clock: time.Now`
}

func Element() ([]byte, error) { // want Element:"reaches .*goroutine: a go statement"
	return json.Marshal([]reflectdep.Spawn{}) // want `dependency: converting \[\]example.com/reflectdep.Spawn to an interface lets reflection call the methods of example.com/reflectdep.Spawn, element of \[\]example.com/reflectdep.Spawn, and .*goroutine: a go statement`
}

func MapKey() string { // want MapKey:"reaches .*time.Now"
	return fmt.Sprint(map[reflectdep.Key]int{}) // want `dependency: converting map\[example.com/reflectdep.Key\]int to an interface lets reflection call the methods of example.com/reflectdep.Key, key of map\[example.com/reflectdep.Key\]int, and .*clock: time.Now`
}

func PointerField(b []byte) error { // want PointerField:"reaches .*time.Sleep"
	var v struct{ P *reflectdep.Into }
	return json.Unmarshal(b, &v) // want `dependency: converting \*struct\{P \*example.com/reflectdep.Into\} to an interface lets reflection call the methods of example.com/reflectdep.Into, field P of struct\{P \*example.com/reflectdep.Into\}, and .*clock: time.Sleep`
}

func Recursive() string { // want Recursive:"reaches .*time.Now"
	return fmt.Sprint(N{}) // want `dependency: converting example.com/reflected.N to an interface lets reflection call the methods of example.com/reflectdep.Stamp, field X of example.com/reflected.N, and .*clock: time.Now`
}

func Nested() string { // want Nested:"reaches .*time.Now"
	return fmt.Sprint(map[string][]struct{ S *[2]reflectdep.Stamp }{}) // want `dependency: converting .* to an interface lets reflection call the methods of example.com/reflectdep.Stamp, element of \[2\]example.com/reflectdep.Stamp, field S of struct\{S \*\[2\]example.com/reflectdep.Stamp\}, element of \[\]struct\{S \*\[2\]example.com/reflectdep.Stamp\}, value of map\[string\]\[\]struct\{S \*\[2\]example.com/reflectdep.Stamp\}, and .*clock: time.Now`
}

func show[T any](t T) string { return fmt.Sprint(t) }

func TypeArgument() string { // want TypeArgument:"reaches .*time.Now"
	return show(struct{ X reflectdep.Stamp }{}) // want `dependency: the type argument struct\{X example.com/reflectdep.Stamp\} lets generic code call the methods of example.com/reflectdep.Stamp, field X of struct\{X example.com/reflectdep.Stamp\}, through reflection, and .*clock: time.Now`
}
