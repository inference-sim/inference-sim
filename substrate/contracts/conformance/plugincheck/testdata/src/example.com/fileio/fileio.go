package fileio // want package:"[)] checked[}]"

import (
	"archive/zip"
	"crypto/tls"
	"debug/elf"
	"debug/macho"
	"debug/pe"
	"fmt"
	htmltemplate "html/template"
	"net"
	"net/http"
	"net/textproto"
	"os"
	"os/exec"
	"os/user"
	"text/template"

	"github.com/inference-sim/inference-sim/sim/loops"
)

type loop struct{}

type dialer interface {
	Dial(string, string) (net.Conn, error)
}

func (loop) Decide(int64) int { // want Decide:"reaches .*os.ReadFile"
	b, _ := os.ReadFile("x")                // want `file or network access: os.ReadFile`
	fmt.Fprintln(os.Stdout, len(b))         // want `file or network access: os.Stdout`
	fmt.Println("x")                        // want `file or network access: fmt.Println`
	_, _ = http.Get("http://x")             // want `file or network access: net/http.Get`
	_ = exec.Command("true").Run()          // want `file or network access: os/exec.Command` `file or network access: \(\*os/exec.Cmd\).Run`
	_, _ = net.Dial("tcp", "x:1")           // want `file or network access: net.Dial`
	_, _ = template.ParseFiles("t")         // want `file or network access: text/template.ParseFiles`
	_, _ = template.New("t").ParseGlob("*") // want `file or network access: \(\*text/template.Template\).ParseGlob`
	_, _ = htmltemplate.ParseGlob("*")      // want `file or network access: html/template.ParseGlob`
	_, _ = tls.Dial("tcp", "x:1", nil)      // want `file or network access: crypto/tls.Dial`
	_, _ = textproto.Dial("tcp", "x:1")     // want `file or network access: net/textproto.Dial`
	_, _ = elf.Open("x")                    // want `file or network access: debug/elf.Open`
	_, _ = macho.Open("x")                  // want `file or network access: debug/macho.Open`
	_, _ = pe.Open("x")                     // want `file or network access: debug/pe.Open`
	_, _ = zip.OpenReader("x")              // want `file or network access: archive/zip.OpenReader`
	_, _ = user.Current()                   // want `file or network access: os/user.Current`
	var d net.Dialer
	var dial dialer = &d // want `dependency: converting \*net.Dialer to an interface .*\(\*net.Dialer\).Dial`
	_ = dial
	fmt.Fprintln(os.Stderr, http.StatusOK, fmt.Sprintf("%d", 1), net.JoinHostPort("x", "1"))
	return 0
}

func init() {
	loops.Seam.Register("fileio", func() (loops.Loop, error) { return loop{}, nil }, struct{}{})
}
