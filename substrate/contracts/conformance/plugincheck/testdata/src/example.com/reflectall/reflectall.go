// Package reflectall has one type for each method the standard library's reflection calls on
// the values within a value (fmt, encoding, encoding/json and v2, encoding/xml, encoding/gob),
// each with a pointer receiver that reads the wall clock.
package reflectall

import (
	"encoding/json/jsontext"
	"encoding/xml"
	"fmt"
	"time"
)

func wait() error { time.Sleep(0); return nil }

type TString struct{}

func (*TString) String() string { return time.Now().String() }

type TGoString struct{}

func (*TGoString) GoString() string { return time.Now().String() }

type TFormat struct{}

func (*TFormat) Format(fmt.State, rune) { time.Now() }

type TError struct{}

func (*TError) Error() string { return time.Now().String() }

type TMarshalText struct{}

func (*TMarshalText) MarshalText() ([]byte, error) { return nil, wait() }

type TUnmarshalText struct{}

func (*TUnmarshalText) UnmarshalText([]byte) error { return wait() }

type TAppendText struct{}

func (*TAppendText) AppendText([]byte) ([]byte, error) { return nil, wait() }

type TMarshalBinary struct{}

func (*TMarshalBinary) MarshalBinary() ([]byte, error) { return nil, wait() }

type TUnmarshalBinary struct{}

func (*TUnmarshalBinary) UnmarshalBinary([]byte) error { return wait() }

type TMarshalJSON struct{}

func (*TMarshalJSON) MarshalJSON() ([]byte, error) { return nil, wait() }

type TUnmarshalJSON struct{}

func (*TUnmarshalJSON) UnmarshalJSON([]byte) error { return wait() }

type TIsZero struct{}

func (*TIsZero) IsZero() bool { return time.Now().IsZero() }

type TMarshalXML struct{}

func (*TMarshalXML) MarshalXML(*xml.Encoder, xml.StartElement) error { return wait() }

type TUnmarshalXML struct{}

func (*TUnmarshalXML) UnmarshalXML(*xml.Decoder, xml.StartElement) error { return wait() }

type TMarshalXMLAttr struct{}

func (*TMarshalXMLAttr) MarshalXMLAttr(xml.Name) (xml.Attr, error) { return xml.Attr{}, wait() }

type TUnmarshalXMLAttr struct{}

func (*TUnmarshalXMLAttr) UnmarshalXMLAttr(xml.Attr) error { return wait() }

type TGobEncode struct{}

func (*TGobEncode) GobEncode() ([]byte, error) { return nil, wait() }

type TGobDecode struct{}

func (*TGobDecode) GobDecode([]byte) error { return wait() }

type TMarshalJSONTo struct{}

func (*TMarshalJSONTo) MarshalJSONTo(*jsontext.Encoder) error { return wait() }

type TUnmarshalJSONFrom struct{}

func (*TUnmarshalJSONFrom) UnmarshalJSONFrom(*jsontext.Decoder) error { return wait() }

// TUint8MarshalJSON and TInt32Format spell byte as uint8 and rune as int32: the same signatures,
// which encoding/json and fmt call alike.
type TUint8MarshalJSON struct{}

func (*TUint8MarshalJSON) MarshalJSON() ([]uint8, error) { return nil, wait() }

type TInt32Format struct{}

func (*TInt32Format) Format(fmt.State, int32) { time.Now() }

// TUint8UnmarshalText and TUint8AppendText take []uint8.
type TUint8UnmarshalText struct{}

func (*TUint8UnmarshalText) UnmarshalText([]uint8) error { return wait() }

type TUint8AppendText struct{}

func (*TUint8AppendText) AppendText([]uint8) ([]uint8, error) { return nil, wait() }
