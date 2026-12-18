package reflected // want package:"[)] checked[}]"

// reflected converts to an interface values whose types have no methods that reach a refused
// use, but whose fields, elements, keys and pointees do: fmt and encoding/json call those
// methods through reflection (inference-sim/inference-sim#3101).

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
	return json.Unmarshal(b, &v) // want `dependency: converting \*struct\{P \*example.com/reflectdep.Into\} to an interface lets reflection call the methods of example.com/reflectdep.Into, field P of struct\{P \*example.com/reflectdep.Into\}, pointee of \*struct\{P \*example.com/reflectdep.Into\}, and .*clock: time.Sleep`
}

func Recursive() string { // want Recursive:"reaches .*time.Now"
	return fmt.Sprint(N{}) // want `dependency: converting example.com/reflected.N to an interface lets reflection call the methods of example.com/reflectdep.Stamp, field X of example.com/reflected.N, and .*clock: time.Now`
}

func Nested() string { // want Nested:"reaches .*time.Now"
	return fmt.Sprint(map[string][]struct{ S *[2]reflectdep.Stamp }{}) // want `dependency: converting .* to an interface lets reflection call the methods of example.com/reflectdep.Stamp, element of \[2\]example.com/reflectdep.Stamp, field S of struct\{S \*\[2\]example.com/reflectdep.Stamp\}, element of \[\]struct\{S \*\[2\]example.com/reflectdep.Stamp\}, value of map\[string\]\[\]struct\{S \*\[2\]example.com/reflectdep.Stamp\}, and .*clock: time.Now`
}

func show[T any](t T) string { return fmt.Sprint(t) }

func showAddr[T any](t T) string { return fmt.Sprint(&t) }

func decode[T any](b []byte) error {
	var t T
	return json.Unmarshal(b, &t)
}

// PS is a named pointer: what it points to is addressable.
type PS *reflectdep.Late

// L is a named slice.
type L []reflectdep.Stamp

type inner struct{ S reflectdep.Stamp }

// Outer embeds an unexported struct of this package.
type Outer struct{ inner }

func TypeArgument() string { // want TypeArgument:"reaches .*time.Now"
	return show(struct{ X reflectdep.Stamp }{}) // want `dependency: the type argument struct\{X example.com/reflectdep.Stamp\} lets generic code call the methods of example.com/reflectdep.Stamp, field X of struct\{X example.com/reflectdep.Stamp\}, through reflection, and .*clock: time.Now`
}

func PointerToPointer() ([]byte, error) { // want PointerToPointer:"reaches .*goroutine: a go statement"
	var p *reflectdep.Spawn
	return json.Marshal(&p) // want `dependency: converting \*\*example.com/reflectdep.Spawn to an interface lets reflection call the methods of example.com/reflectdep.Spawn, pointee of \*\*example.com/reflectdep.Spawn, and .*goroutine: a go statement`
}

func NamedPointer() string { // want NamedPointer:"reaches .*time.Now"
	return fmt.Sprint(PS(&reflectdep.Late{})) // want `dependency: converting example.com/reflected.PS to an interface lets reflection call the methods of example.com/reflectdep.Late, pointee of example.com/reflected.PS, and .*clock: time.Now`
}

func TypeArgumentAddressed() string { // want TypeArgumentAddressed:"reaches .*time.Now"
	return showAddr(reflectdep.Late{}) // want `dependency: the type argument example.com/reflectdep.Late lets generic code call the methods of example.com/reflectdep.Late, pointee of \*example.com/reflectdep.Late, through reflection, and .*clock: time.Now`
}

func TypeArgumentDecoded(b []byte) error { // want TypeArgumentDecoded:"reaches .*time.Sleep"
	return decode[reflectdep.Into](b) // want `dependency: the type argument example.com/reflectdep.Into lets generic code call the methods of example.com/reflectdep.Into, pointee of \*example.com/reflectdep.Into, through reflection, and .*clock: time.Sleep`
}

func OmitZero() ([]byte, error) { // want OmitZero:"reaches .*time.Now"
	return json.Marshal(struct { // want `dependency: converting struct\{Z example.com/reflectdep.Zero "json:\\",omitzero\\""\} to an interface lets reflection call the methods of example.com/reflectdep.Zero, field Z of .*clock: time.Now`
		Z reflectdep.Zero `json:",omitzero"`
	}{})
}

func NamedSlice() string { // want NamedSlice:"reaches .*time.Now"
	return fmt.Sprint(L{}) // want `dependency: converting example.com/reflected.L to an interface lets reflection call the methods of example.com/reflectdep.Stamp, element of example.com/reflected.L, and .*clock: time.Now`
}

func EmbeddedHere() string { // want EmbeddedHere:"reaches .*time.Now"
	return fmt.Sprint(Outer{}) // want `dependency: converting example.com/reflected.Outer to an interface lets reflection call the methods of example.com/reflectdep.Stamp, field S of example.com/reflected.inner, field inner of example.com/reflected.Outer, and .*clock: time.Now`
}

func EmbeddedThere() string { // want EmbeddedThere:"reaches .*time.Now"
	return fmt.Sprint(reflectdep.Outer{}) // want `dependency: converting example.com/reflectdep.Outer to an interface lets reflection call the methods of example.com/reflectdep.Stamp, field S of example.com/reflectdep.inner, field inner of example.com/reflectdep.Outer, and .*clock: time.Now`
}

func GenericType() string { // want GenericType:"reaches .*time.Now"
	return fmt.Sprint(reflectdep.Box[reflectdep.Stamp]{}) // want `dependency: converting example.com/reflectdep.Box\[example.com/reflectdep.Stamp\] to an interface lets reflection call the methods of example.com/reflectdep.Stamp, field X of example.com/reflectdep.Box\[example.com/reflectdep.Stamp\], and .*clock: time.Now` `dependency: the type argument example.com/reflectdep.Stamp lets generic code call its methods`
}
