package reflectgood // want package:"[)] checked[}]"

// reflectgood converts to an interface values whose fields, elements, keys and pointees are of
// a dependency's types whose methods reach nothing refused, so nothing is reported. A method no
// reflection of the standard library calls (Fill) is not judged on them, nor one whose name is a
// reflected method's but whose signature is not (Layout's Format), nor the methods of an
// unexported field (reflection cannot call a method on a value read through one, and fmt and
// encoding/json skip it), nor those of a channel's elements (no reflector receives them).

import (
	"encoding/json"
	"fmt"

	"example.com/reflectdep"
)

type state struct {
	C     reflectdep.Clean
	Ptr   *reflectdep.Clean
	List  []reflectdep.Clean
	Table map[reflectdep.Clean][2]*reflectdep.Clean
	Ch    chan reflectdep.Stamp // a channel's elements are not reached
	Lay   []reflectdep.Layout   // its Format is not fmt.Formatter's
	Self  *state
	Fill  []reflectdep.Fill // its Fill method is called by name only
	stamp reflectdep.Stamp  // unexported: never reached through reflection
}

func Print() string { return fmt.Sprint(state{}, &state{}) }

func Encode() ([]byte, error) { return json.Marshal([]state{}) }

func Decode(b []byte) error {
	var v map[string]*state
	return json.Unmarshal(b, &v)
}
