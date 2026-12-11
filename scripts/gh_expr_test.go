package scripts_test

import (
	"encoding/json"
	"fmt"
	"strings"
)

// --- a minimal evaluator for the subset of GitHub expression syntax the workflows use -----
//
// Grammar: or := and ('||' and)* ; and := cmp ('&&' cmp)* ; cmp := unary (('=='|'!=') unary)?
// unary := '!' unary | primary ; primary := '(' or ')' | call | path | string
// Supported calls: contains, startsWith, endsWith, format, fromJSON.
// `&&` and `||` yield one of their operands, not a boolean, as GitHub's do: that is how
// claude.yml's checkout `ref:` evaluates to a string (claude_workflow_test.go).
// Anything outside that is an error rather than a guess, so an expression this cannot model
// fails the test loudly instead of being silently mis-evaluated.

func evalGitHubExpr(src string, ctx map[string]any) (bool, error) {
	v, err := evalGitHubExprValue(src, ctx)
	return truthy(v), err
}

func evalGitHubExprValue(src string, ctx map[string]any) (any, error) {
	toks, err := lexGitHubExpr(src)
	if err != nil {
		return nil, err
	}
	p := &exprParser{toks: toks, ctx: ctx}
	v, err := p.parseOr()
	if err != nil {
		return nil, err
	}
	if p.pos != len(p.toks) {
		return nil, fmt.Errorf("trailing tokens after the expression (at token %d)", p.pos)
	}
	return v, nil
}

type exprToken struct {
	kind string // "(" ")" "," "op" "ident" "str"
	val  string
}

func lexGitHubExpr(src string) ([]exprToken, error) {
	var toks []exprToken
	for i := 0; i < len(src); {
		c := src[i]
		switch {
		case c == ' ' || c == '\t' || c == '\n' || c == '\r':
			i++
		case c == '(' || c == ')' || c == ',':
			toks = append(toks, exprToken{kind: string(c)})
			i++
		case strings.HasPrefix(src[i:], "=="), strings.HasPrefix(src[i:], "!="):
			toks = append(toks, exprToken{kind: "op", val: src[i : i+2]})
			i += 2
		case c == '!':
			toks = append(toks, exprToken{kind: "op", val: "!"})
			i++
		case strings.HasPrefix(src[i:], "&&"), strings.HasPrefix(src[i:], "||"):
			toks = append(toks, exprToken{kind: "op", val: src[i : i+2]})
			i += 2
		case c == '\'':
			// Single-quoted literal; '' is an escaped quote and there are no others. That
			// absence is why the gate needs fromJSON to obtain a newline.
			var sb strings.Builder
			j := i + 1
			for j < len(src) {
				if src[j] == '\'' {
					if j+1 < len(src) && src[j+1] == '\'' {
						sb.WriteByte('\'')
						j += 2
						continue
					}
					break
				}
				sb.WriteByte(src[j])
				j++
			}
			if j >= len(src) {
				return nil, fmt.Errorf("unterminated string literal at offset %d", i)
			}
			toks = append(toks, exprToken{kind: "str", val: sb.String()})
			i = j + 1
		default:
			j := i
			for j < len(src) && (isIdentByte(src[j])) {
				j++
			}
			if j == i {
				return nil, fmt.Errorf("unsupported character %q at offset %d", c, i)
			}
			toks = append(toks, exprToken{kind: "ident", val: src[i:j]})
			i = j
		}
	}
	return toks, nil
}

func isIdentByte(c byte) bool {
	return c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= '0' && c <= '9' ||
		c == '.' || c == '_' || c == '-' || c == '*'
}

type exprParser struct {
	toks []exprToken
	pos  int
	ctx  map[string]any
}

func (p *exprParser) peek() (exprToken, bool) {
	if p.pos >= len(p.toks) {
		return exprToken{}, false
	}
	return p.toks[p.pos], true
}

func (p *exprParser) parseOr() (any, error) {
	left, err := p.parseAnd()
	if err != nil {
		return nil, err
	}
	for {
		t, ok := p.peek()
		if !ok || t.kind != "op" || t.val != "||" {
			return left, nil
		}
		p.pos++
		right, err := p.parseAnd()
		if err != nil {
			return nil, err
		}
		if !truthy(left) {
			left = right
		}
	}
}

func (p *exprParser) parseAnd() (any, error) {
	left, err := p.parseCmp()
	if err != nil {
		return nil, err
	}
	for {
		t, ok := p.peek()
		if !ok || t.kind != "op" || t.val != "&&" {
			return left, nil
		}
		p.pos++
		right, err := p.parseCmp()
		if err != nil {
			return nil, err
		}
		if truthy(left) {
			left = right
		}
	}
}

func (p *exprParser) parseCmp() (any, error) {
	left, err := p.parseUnary()
	if err != nil {
		return nil, err
	}
	t, ok := p.peek()
	if !ok || t.kind != "op" || (t.val != "==" && t.val != "!=") {
		return left, nil
	}
	p.pos++
	right, err := p.parseUnary()
	if err != nil {
		return nil, err
	}
	eq, err := exprEqual(left, right)
	if err != nil {
		return nil, err
	}
	return eq == (t.val == "=="), nil
}

// exprEqual models `==` for the operands it is given today: two strings compare
// case-insensitively, as GitHub documents, and two nulls are equal. GitHub coerces mixed types
// to numbers, which this does not model, so a mixed comparison is an error rather than a guess.
func exprEqual(a, b any) (bool, error) {
	as, aok := a.(string)
	bs, bok := b.(string)
	switch {
	case aok && bok:
		return strings.EqualFold(as, bs), nil
	case a == nil && b == nil:
		return true, nil
	default:
		return false, fmt.Errorf("this evaluator does not model == between %T and %T", a, b)
	}
}

func (p *exprParser) parseUnary() (any, error) {
	if t, ok := p.peek(); ok && t.kind == "op" && t.val == "!" {
		p.pos++
		v, err := p.parseUnary()
		if err != nil {
			return nil, err
		}
		return !truthy(v), nil
	}
	return p.parsePrimary()
}

func (p *exprParser) parsePrimary() (any, error) {
	t, ok := p.peek()
	if !ok {
		return nil, fmt.Errorf("expression ended where a value was expected")
	}
	switch t.kind {
	case "(":
		p.pos++
		v, err := p.parseOr()
		if err != nil {
			return nil, err
		}
		next, ok := p.peek()
		if !ok || next.kind != ")" {
			return nil, fmt.Errorf("unclosed parenthesis")
		}
		p.pos++
		return v, nil
	case "str":
		p.pos++
		return t.val, nil
	case "ident":
		p.pos++
		if next, ok := p.peek(); ok && next.kind == "(" {
			args, err := p.parseArgs()
			if err != nil {
				return nil, err
			}
			return callExprFunc(t.val, args)
		}
		// A context path. An unknown one is nil (falsy), exactly as an absent payload field
		// is in Actions — so the gate fails closed rather than erroring here.
		return p.ctx[t.val], nil
	default:
		return nil, fmt.Errorf("unexpected %q where a value was expected", t.kind)
	}
}

func (p *exprParser) parseArgs() ([]any, error) {
	p.pos++ // consume "("
	var args []any
	if t, ok := p.peek(); ok && t.kind == ")" {
		p.pos++
		return args, nil
	}
	for {
		v, err := p.parseOr()
		if err != nil {
			return nil, err
		}
		args = append(args, v)
		t, ok := p.peek()
		if !ok {
			return nil, fmt.Errorf("unterminated argument list")
		}
		p.pos++
		switch t.kind {
		case ",":
			continue
		case ")":
			return args, nil
		default:
			return nil, fmt.Errorf("unexpected %q in an argument list", t.kind)
		}
	}
}

// foldExprCase normalizes both operands of a string comparison. GitHub documents contains,
// startsWith and endsWith as "not case sensitive", so a model that compared case-sensitively
// would disagree with the runtime in the permissive direction: it would report that a
// mixed-case `/Archon-PR-Review` does not fire when GitHub fires on it, and — the direction
// that actually matters — that a mixed-case `/archon-pr-review-CLAUDE` escapes the exclusion
// conjunct when GitHub excludes it. Both operands are folded, matching the runtime.
func foldExprCase(a, b any) (string, string) {
	return strings.ToLower(asString(a)), strings.ToLower(asString(b))
}

func callExprFunc(name string, args []any) (any, error) {
	switch strings.ToLower(name) {
	case "contains":
		if len(args) != 2 {
			return nil, fmt.Errorf("contains takes 2 arguments, got %d", len(args))
		}
		s, sub := foldExprCase(args[0], args[1])
		return strings.Contains(s, sub), nil
	case "startswith":
		if len(args) != 2 {
			return nil, fmt.Errorf("startsWith takes 2 arguments, got %d", len(args))
		}
		s, prefix := foldExprCase(args[0], args[1])
		return strings.HasPrefix(s, prefix), nil
	case "endswith":
		if len(args) != 2 {
			return nil, fmt.Errorf("endsWith takes 2 arguments, got %d", len(args))
		}
		s, suffix := foldExprCase(args[0], args[1])
		return strings.HasSuffix(s, suffix), nil
	case "format":
		if len(args) == 0 {
			return nil, fmt.Errorf("format takes at least 1 argument")
		}
		out := asString(args[0])
		for i, a := range args[1:] {
			out = strings.ReplaceAll(out, fmt.Sprintf("{%d}", i), asString(a))
		}
		return out, nil
	case "fromjson":
		if len(args) != 1 {
			return nil, fmt.Errorf("fromJSON takes 1 argument, got %d", len(args))
		}
		var v any
		if err := json.Unmarshal([]byte(asString(args[0])), &v); err != nil {
			return nil, fmt.Errorf("fromJSON(%q): %v", asString(args[0]), err)
		}
		return v, nil
	default:
		return nil, fmt.Errorf("this evaluator does not model the function %q: it was "+
			"written for the functions the workflow expressions under test use; extend it "+
			"deliberately rather than loosening the test", name)
	}
}

func asString(v any) string {
	switch s := v.(type) {
	case nil:
		return ""
	case string:
		return s
	case bool:
		if s {
			return "true"
		}
		return "false"
	default:
		return fmt.Sprint(v)
	}
}

func truthy(v any) bool {
	switch b := v.(type) {
	case nil:
		return false
	case bool:
		return b
	case string:
		return b != ""
	case float64:
		return b != 0
	default:
		return true
	}
}
