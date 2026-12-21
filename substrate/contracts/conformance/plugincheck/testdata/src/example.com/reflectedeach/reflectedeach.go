package reflectedeach // want package:"[)] checked[}]"

// reflectedeach converts, for each method the standard library's reflection calls, a slice of a
// dependency's type whose only method is that one, reaching a refused use: dropping a method from
// the check's list makes its function's expectations fail.

import (
	"fmt"

	"example.com/reflectall"
)

func String() string { return fmt.Sprint([]reflectall.TString{}) } // want String:"reaches .*time" `lets reflection call the methods of example.com/reflectall.TString, element of .*time`

func GoString() string { return fmt.Sprint([]reflectall.TGoString{}) } // want GoString:"reaches .*time" `lets reflection call the methods of example.com/reflectall.TGoString, element of .*time`

func Format() string { return fmt.Sprint([]reflectall.TFormat{}) } // want Format:"reaches .*time" `lets reflection call the methods of example.com/reflectall.TFormat, element of .*time`

func Error() string { return fmt.Sprint([]reflectall.TError{}) } // want Error:"reaches .*time" `lets reflection call the methods of example.com/reflectall.TError, element of .*time`

func MarshalText() string { return fmt.Sprint([]reflectall.TMarshalText{}) } // want MarshalText:"reaches .*time" `lets reflection call the methods of example.com/reflectall.TMarshalText, element of .*time`

func UnmarshalText() string { return fmt.Sprint([]reflectall.TUnmarshalText{}) } // want UnmarshalText:"reaches .*time" `lets reflection call the methods of example.com/reflectall.TUnmarshalText, element of .*time`

func AppendText() string { return fmt.Sprint([]reflectall.TAppendText{}) } // want AppendText:"reaches .*time" `lets reflection call the methods of example.com/reflectall.TAppendText, element of .*time`

func MarshalBinary() string { return fmt.Sprint([]reflectall.TMarshalBinary{}) } // want MarshalBinary:"reaches .*time" `lets reflection call the methods of example.com/reflectall.TMarshalBinary, element of .*time`

func UnmarshalBinary() string { return fmt.Sprint([]reflectall.TUnmarshalBinary{}) } // want UnmarshalBinary:"reaches .*time" `lets reflection call the methods of example.com/reflectall.TUnmarshalBinary, element of .*time`

func MarshalJSON() string { return fmt.Sprint([]reflectall.TMarshalJSON{}) } // want MarshalJSON:"reaches .*time" `lets reflection call the methods of example.com/reflectall.TMarshalJSON, element of .*time`

func UnmarshalJSON() string { return fmt.Sprint([]reflectall.TUnmarshalJSON{}) } // want UnmarshalJSON:"reaches .*time" `lets reflection call the methods of example.com/reflectall.TUnmarshalJSON, element of .*time`

func IsZero() string { return fmt.Sprint([]reflectall.TIsZero{}) } // want IsZero:"reaches .*time" `lets reflection call the methods of example.com/reflectall.TIsZero, element of .*time`

func MarshalXML() string { return fmt.Sprint([]reflectall.TMarshalXML{}) } // want MarshalXML:"reaches .*time" `lets reflection call the methods of example.com/reflectall.TMarshalXML, element of .*time`

func UnmarshalXML() string { return fmt.Sprint([]reflectall.TUnmarshalXML{}) } // want UnmarshalXML:"reaches .*time" `lets reflection call the methods of example.com/reflectall.TUnmarshalXML, element of .*time`

func MarshalXMLAttr() string { return fmt.Sprint([]reflectall.TMarshalXMLAttr{}) } // want MarshalXMLAttr:"reaches .*time" `lets reflection call the methods of example.com/reflectall.TMarshalXMLAttr, element of .*time`

func UnmarshalXMLAttr() string { return fmt.Sprint([]reflectall.TUnmarshalXMLAttr{}) } // want UnmarshalXMLAttr:"reaches .*time" `lets reflection call the methods of example.com/reflectall.TUnmarshalXMLAttr, element of .*time`

func GobEncode() string { return fmt.Sprint([]reflectall.TGobEncode{}) } // want GobEncode:"reaches .*time" `lets reflection call the methods of example.com/reflectall.TGobEncode, element of .*time`

func GobDecode() string { return fmt.Sprint([]reflectall.TGobDecode{}) } // want GobDecode:"reaches .*time" `lets reflection call the methods of example.com/reflectall.TGobDecode, element of .*time`

func MarshalJSONTo() string { return fmt.Sprint([]reflectall.TMarshalJSONTo{}) } // want MarshalJSONTo:"reaches .*time" `lets reflection call the methods of example.com/reflectall.TMarshalJSONTo, element of .*time`

func UnmarshalJSONFrom() string { return fmt.Sprint([]reflectall.TUnmarshalJSONFrom{}) } // want UnmarshalJSONFrom:"reaches .*time" `lets reflection call the methods of example.com/reflectall.TUnmarshalJSONFrom, element of .*time`

func Uint8MarshalJSON() string { return fmt.Sprint([]reflectall.TUint8MarshalJSON{}) } // want Uint8MarshalJSON:"reaches .*time" `lets reflection call the methods of example.com/reflectall.TUint8MarshalJSON, element of .*time`

func Int32Format() string { return fmt.Sprint([]reflectall.TInt32Format{}) } // want Int32Format:"reaches .*time" `lets reflection call the methods of example.com/reflectall.TInt32Format, element of .*time`

func Uint8UnmarshalText() string { return fmt.Sprint([]reflectall.TUint8UnmarshalText{}) } // want Uint8UnmarshalText:"reaches .*time" `lets reflection call the methods of example.com/reflectall.TUint8UnmarshalText, element of .*time`

func Uint8AppendText() string { return fmt.Sprint([]reflectall.TUint8AppendText{}) } // want Uint8AppendText:"reaches .*time" `lets reflection call the methods of example.com/reflectall.TUint8AppendText, element of .*time`
