package plugincheck

import (
	"go/types"
	"strings"
)

// The standard library is judged by function, not by package: a call of net.ParseIP is allowed
// and one of net.Dial is not. Its packages fall into four kinds (stdlib): allowed whole,
// allowed but for listed members, refused but for listed members, and refused whole. A package
// the table does not name is refused whole, so a package added to the standard library, or one
// the table overlooked, is refused until it is reviewed: an allowlist of packages can be made
// complete, where a list of forbidden functions across the whole standard library cannot.

// category is the kind of a refused use, which leads its diagnostic.
type category int

const (
	catClock category = iota + 1
	catZone
	catGoroutine
	catRandom
	catIO
	catHost
	catReflect
	catUnlisted
)

// message is the diagnostic for a refused use of full, the object's full name.
func (c category) message(full, pkg string) string {
	switch c {
	case catClock:
		return "clock: " + full + " reads or waits on the wall clock; a plugin reads only the simulated time it is handed (#2888 H5)"
	case catZone:
		return "host environment: " + full + " uses the host's local time zone, read from the host's zone files; a plugin uses UTC or a zone it builds itself (INV-6, #2888 H5)"
	case catGoroutine:
		return "goroutine: " + full + " starts a goroutine; a plugin runs at a simulated instant on the event loop's one goroutine (#2888 H5)"
	case catRandom:
		return "randomness: " + full + " is randomness not drawn from the streams BLIS hands the plugin; draw from plugin.Streams (DEV-6, #2888 H5)"
	case catIO:
		return "file or network access: " + full + "; a plugin reads and writes nothing outside the run (#2888 H5)"
	case catHost:
		return "host environment: " + full + " reads or changes the host's environment or process, so a run would depend on the host; a plugin's inputs are its settings and the calls it is handed (INV-6, #2888 H5)"
	case catReflect:
		return "unchecked call: " + full + " calls a method chosen at run time, which the check cannot follow (#2888 H5)"
	default:
		return "standard library: " + full + " is in " + pkg + ", which is not among the standard-library packages the check allows; it refuses a package it has not reviewed (#2888 H5)"
	}
}

type kind int

const (
	allowWhole   kind = iota + 1 // every member allowed
	allowExcept                  // every member allowed but those listed
	refuseExcept                 // every member refused (with the package's category) but those listed
	refuseWhole                  // every function, method and variable refused
)

// policy is how a standard-library package is judged. Types and constants are always allowed:
// naming one does nothing. members are keyed "Name" for a function or variable and "Type.Method"
// for a method ("Type.*" for every method of a type); for allowExcept the value is the refused
// member's category, for refuseExcept any value marks the member allowed (0) or refuses it with
// its own category.
type policy struct {
	kind    kind
	cat     category
	members map[string]category
}

func names(cat category, ns ...string) map[string]category {
	m := make(map[string]category, len(ns))
	for _, n := range ns {
		m[n] = cat
	}
	return m
}

func merge(ms ...map[string]category) map[string]category {
	out := map[string]category{}
	for _, m := range ms {
		for k, v := range m {
			out[k] = v
		}
	}
	return out
}

// allowedWhole are the standard-library packages that compute and do nothing else: no clock,
// goroutine, randomness, file, network or host state is reachable through them except through a
// value a plugin hands them (an io.Reader, an fs.FS), which the check judges where it is made.
var allowedWhole = []string{
	"archive/tar", "bufio", "bytes", "cmp", "compress/bzip2", "compress/flate", "compress/gzip",
	"compress/lzw", "compress/zlib", "container/heap", "container/list", "container/ring", "crypto",
	"crypto/aes", "crypto/cipher", "crypto/des", "crypto/hkdf", "crypto/hmac", "crypto/md5",
	"crypto/pbkdf2", "crypto/rc4", "crypto/sha1", "crypto/sha256", "crypto/sha3", "crypto/sha512",
	"crypto/subtle", "debug/dwarf", "debug/gosym", "embed", "encoding", "encoding/ascii85",
	"encoding/asn1", "encoding/base32", "encoding/base64", "encoding/binary", "encoding/csv",
	"encoding/gob", "encoding/hex", "encoding/json", "encoding/json/jsontext", "encoding/json/v2",
	"encoding/pem", "encoding/xml", "errors", "go/ast", "go/constant", "go/doc/comment", "go/format",
	"go/printer", "go/scanner", "go/token", "go/version", "hash", "hash/adler32", "hash/crc32",
	"hash/crc64", "hash/fnv", "html", "image", "image/color", "image/color/palette", "image/draw",
	"image/gif", "image/jpeg", "image/png", "index/suffixarray", "io", "io/fs", "iter", "maps", "math",
	"math/big", "math/bits", "math/cmplx", "mime/quotedprintable", "net/netip", "net/url", "path",
	"regexp", "regexp/syntax", "slices", "sort", "strconv", "strings", "structs", "sync/atomic",
	"text/scanner", "text/tabwriter", "text/template/parse", "time/tzdata", "unicode",
	"unicode/utf16", "unicode/utf8", "unique", "unsafe",
}

// errorTypes are the methods of a package's error and address types, which only describe a value.
func methodsOf(types ...string) map[string]category {
	m := map[string]category{}
	for _, t := range types {
		m[t+".*"] = 0
	}
	return m
}

var templateFiles = names(catIO, "ParseFiles", "ParseGlob", "Template.ParseFiles", "Template.ParseGlob")

var stdlib = map[string]policy{
	"time": {kind: allowExcept, members: merge(
		names(catClock, "Now", "Since", "Until", "Sleep", "After", "AfterFunc", "Tick", "NewTimer", "NewTicker"),
		names(catZone, "LoadLocation", "Local", "Time.Local", "Unix", "UnixMilli", "UnixMicro", "Parse"))},
	"context": {kind: allowExcept, members: merge(
		names(catClock, "WithTimeout", "WithDeadline", "WithTimeoutCause", "WithDeadlineCause"),
		names(catGoroutine, "AfterFunc"))},
	"sync": {kind: allowExcept, members: names(catGoroutine, "WaitGroup.Go")},
	"fmt":  {kind: allowExcept, members: names(catIO, "Print", "Printf", "Println", "Scan", "Scanf", "Scanln")},
	"reflect": {kind: allowExcept, members: names(catReflect,
		"Value.Call", "Value.CallSlice", "Value.Method", "Value.MethodByName", "Type.Method", "Type.MethodByName")},
	"text/template":   {kind: allowExcept, members: templateFiles},
	"html/template":   {kind: allowExcept, members: templateFiles},
	"archive/zip":     {kind: allowExcept, members: names(catIO, "OpenReader")},
	"debug/elf":       {kind: allowExcept, members: names(catIO, "Open")},
	"debug/macho":     {kind: allowExcept, members: names(catIO, "Open", "OpenFat")},
	"debug/pe":        {kind: allowExcept, members: names(catIO, "Open")},
	"debug/plan9obj":  {kind: allowExcept, members: names(catIO, "Open")},
	"debug/buildinfo": {kind: allowExcept, members: names(catIO, "ReadFile")},
	"path/filepath":   {kind: allowExcept, members: names(catIO, "Walk", "WalkDir", "Glob", "Abs", "EvalSymlinks")},
	"io/ioutil":       {kind: allowExcept, members: names(catIO, "ReadFile", "WriteFile", "ReadDir", "TempFile", "TempDir")},
	// math/rand and math/rand/v2: every function and variable but NewZipf, which wraps a stream it
	// is passed (DEV-6); the methods of the streams themselves are allowed (randPolicy).

	"os": {kind: refuseExcept, cat: catIO, members: merge(
		names(0, "Stderr", "ErrInvalid", "ErrPermission", "ErrExist", "ErrNotExist", "ErrClosed",
			"ErrNoDeadline", "ErrDeadlineExceeded", "ErrProcessDone", "IsExist", "IsNotExist",
			"IsPermission", "IsTimeout", "IsPathSeparator", "NewSyscallError", "Expand", "SameFile"),
		// The only file a plugin can hold is os.Stderr: every way to open one is refused.
		methodsOf("File", "PathError", "LinkError", "SyscallError", "ProcessState"),
		names(catHost, "Getenv", "LookupEnv", "Environ", "ExpandEnv", "Setenv", "Unsetenv", "Clearenv",
			"Hostname", "Args", "Exit", "Getpid", "Getppid", "Getuid", "Geteuid", "Getgid", "Getegid",
			"Getgroups", "Getpagesize", "Executable", "UserHomeDir", "UserCacheDir", "UserConfigDir",
			"TempDir", "FindProcess", "StartProcess", "Process.*"))},
	"net": {kind: refuseExcept, cat: catIO, members: merge(
		names(0, "ParseIP", "ParseCIDR", "SplitHostPort", "JoinHostPort", "IPv4", "IPv4Mask", "CIDRMask",
			"ParseMAC", "TCPAddrFromAddrPort", "UDPAddrFromAddrPort", "IPv4bcast", "IPv4allsys",
			"IPv4allrouter", "IPv4zero", "IPv6zero", "IPv6unspecified", "IPv6loopback",
			"IPv6interfacelocalallnodes", "IPv6linklocalallnodes", "IPv6linklocalallrouters", "ErrClosed",
			"ErrWriteToConnected"),
		methodsOf("IP", "IPMask", "IPNet", "HardwareAddr", "IPAddr", "TCPAddr", "UDPAddr", "UnixAddr",
			"Flags", "AddrError", "ParseError", "OpError", "DNSError", "InvalidAddrError",
			"UnknownNetworkError", "DNSConfigError"))},
	"net/http": {kind: refuseExcept, cat: catIO, members: merge(
		names(0, "StatusText", "CanonicalHeaderKey", "DetectContentType", "ParseHTTPVersion", "ParseTime"),
		methodsOf("Header", "ProtocolError", "MaxBytesError"))},
	"net/textproto": {kind: refuseExcept, cat: catIO, members: merge(
		names(0, "CanonicalMIMEHeaderKey", "TrimString", "TrimBytes"),
		methodsOf("MIMEHeader", "Error", "ProtocolError"))},
	"runtime": {kind: refuseExcept, cat: catHost, members: merge(
		names(0, "KeepAlive", "Caller", "Callers", "CallersFrames", "FuncForPC", "Version"),
		methodsOf("Func", "Frames", "TypeAssertionError", "PanicNilError", "Error"),
		names(catGoroutine, "SetFinalizer", "AddCleanup"))},
	"runtime/debug": {kind: refuseExcept, cat: catHost, members: merge(
		names(0, "ReadBuildInfo", "ParseBuildInfo"), methodsOf("BuildInfo", "Module", "BuildSetting"))},

	"crypto/rand":  {kind: refuseWhole, cat: catRandom},
	"hash/maphash": {kind: refuseWhole, cat: catRandom}, // a zero Hash seeds itself at random
	"uuid":         {kind: refuseWhole, cat: catRandom},
	"log":          {kind: refuseWhole, cat: catClock}, // the standard logger stamps each line
	"log/slog":     {kind: refuseWhole, cat: catClock}, // every record is stamped with time.Now
	"log/syslog":   {kind: refuseWhole, cat: catIO},
	"crypto/tls":   {kind: refuseWhole, cat: catIO},
	"crypto/x509":  {kind: refuseWhole, cat: catIO}, // reads the host's certificate pool
	"os/exec":      {kind: refuseWhole, cat: catIO},
	"os/user":      {kind: refuseWhole, cat: catIO},
	"os/signal":    {kind: refuseWhole, cat: catHost},
	"syscall":      {kind: refuseWhole, cat: catIO},
	"plugin":       {kind: refuseWhole, cat: catIO},
	"mime":         {kind: refuseWhole, cat: catIO}, // reads the host's MIME tables
	"go/build":     {kind: refuseWhole, cat: catIO},
	"go/importer":  {kind: refuseWhole, cat: catIO},
	"go/parser":    {kind: refuseWhole, cat: catIO},
}

func init() {
	for _, p := range allowedWhole {
		stdlib[p] = policy{kind: allowWhole}
	}
	for _, p := range []string{"net/http/cgi", "net/http/cookiejar", "net/http/fcgi", "net/http/httptest",
		"net/http/httptrace", "net/http/httputil", "net/http/pprof", "net/mail", "net/rpc", "net/rpc/jsonrpc",
		"net/smtp", "runtime/pprof", "runtime/trace", "database/sql", "database/sql/driver", "expvar",
		"mime/multipart"} {
		stdlib[p] = policy{kind: refuseWhole, cat: catIO}
	}
}

// stdPolicy is the policy of a standard-library package; one the table does not name is refused.
func stdPolicy(path string) policy {
	if p, ok := stdlib[path]; ok {
		return p
	}
	return policy{kind: refuseWhole, cat: catUnlisted}
}

// memberKey is obj's key in a policy's members, and whether obj is a method.
func memberKey(obj types.Object) (string, bool) {
	fn, ok := obj.(*types.Func)
	if !ok {
		return obj.Name(), false
	}
	recv := fn.Type().(*types.Signature).Recv()
	if recv == nil {
		return obj.Name(), false
	}
	t := recv.Type()
	if p, ok := t.(*types.Pointer); ok {
		t = p.Elem()
	}
	if n, ok := t.(*types.Named); ok {
		return n.Origin().Obj().Name() + "." + obj.Name(), true
	}
	return "." + obj.Name(), true
}

// fullName names obj in a diagnostic.
func fullName(obj types.Object) string {
	if fn, ok := obj.(*types.Func); ok {
		return fn.FullName()
	}
	return obj.Pkg().Path() + "." + obj.Name()
}

// stdRefused returns the category of a refused use of obj, a member of a standard-library
// package, or 0. Only functions, methods and package-level variables can be refused.
func stdRefused(obj types.Object) category {
	switch o := obj.(type) {
	case *types.Func:
	case *types.Var:
		if o.IsField() || o.Parent() != o.Pkg().Scope() {
			return 0 // a field, parameter or local
		}
	default:
		return 0 // types, constants, labels, package names
	}
	path := obj.Pkg().Path()
	key, method := memberKey(obj)
	if path == "math/rand" || path == "math/rand/v2" {
		if method || obj.Name() == "NewZipf" {
			return 0
		}
		return catRandom
	}
	typ, _, _ := strings.Cut(key, ".")
	p := stdPolicy(path)
	switch p.kind {
	case allowWhole:
		return 0
	case allowExcept:
		return p.members[key]
	case refuseExcept:
		if c, ok := p.members[key]; ok {
			return c
		}
		if c, ok := p.members[typ+".*"]; ok && method {
			return c
		}
		return p.cat
	default:
		return p.cat
	}
}

// stdMessage is the diagnostic for a refused use of a standard-library member, or "".
func stdMessage(obj types.Object) string {
	c := stdRefused(obj)
	if c == 0 {
		return ""
	}
	return c.message(fullName(obj), obj.Pkg().Path())
}

// stdTypeRefused reports whether a value of a standard-library type converted to an interface
// can reach a refused method. Only the packages refused but for listed members, or whole, have
// such types (an http.Client, a net.Dialer, an os.Process): in the others a refused method acts
// on a value that only a refused function makes (a time.Timer), or does nothing a call of an
// allowed method could not (time.Time's Local, reached through an interface).
func stdTypeRefused(pkg string) bool {
	k := stdPolicy(pkg).kind
	return k == refuseExcept || k == refuseWhole
}
