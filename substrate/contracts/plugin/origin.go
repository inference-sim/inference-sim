package plugin

import (
	"reflect"
	"runtime"
	"strconv"
	"strings"
)

// Package is the import path of the package that defines the factory this instance was built
// from: "main" for a factory in the binary's main package. It is read from the binary's symbol
// table, never from the plugin, so the Result can take the module the plugin's code was built
// from out of the build information (#2888 H2). A factory made by a helper of another package
// (a closure that helper returns) is that package's, so a plugin registers a function of its own
// package. Empty when the symbol table names no function for the factory.
func (in *Instance[I, R]) Package() string { return in.pkg }

// factoryPackage is the import path of the package that defines f, from its symbol name:
// "example.com/m/p.New", "example.com/m/p.init.func1", "example.com/m/p.New[...]" or
// "example.com/m/p.(*T).New-fm" are package example.com/m/p. The toolchain escapes a '.' in the
// last element of the path ("gopkg.in/yaml%2ev3.F"), so the first '.' after the last '/' ends
// the path, which is then unescaped.
func factoryPackage(f any) string {
	fn := runtime.FuncForPC(reflect.ValueOf(f).Pointer())
	if fn == nil {
		return ""
	}
	return packageOfSymbol(fn.Name())
}

// packageOfSymbol is the import path in a function's symbol name, "" when it names none.
func packageOfSymbol(name string) string {
	if i := strings.IndexByte(name, '['); i >= 0 {
		name = name[:i] // a generic instantiation's type arguments may hold '/' and '.'
	}
	slash := strings.LastIndexByte(name, '/')
	dot := strings.IndexByte(name[slash+1:], '.')
	if dot < 0 {
		return ""
	}
	return unescapePath(name[:slash+1+dot])
}

// unescapePath undoes the toolchain's %xx escaping of a symbol's package path.
func unescapePath(p string) string {
	if !strings.Contains(p, "%") {
		return p
	}
	var b strings.Builder
	for i := 0; i < len(p); i++ {
		if p[i] == '%' && i+2 < len(p) {
			if v, err := strconv.ParseUint(p[i+1:i+3], 16, 8); err == nil {
				b.WriteByte(byte(v))
				i += 2
				continue
			}
		}
		b.WriteByte(p[i])
	}
	return b.String()
}
