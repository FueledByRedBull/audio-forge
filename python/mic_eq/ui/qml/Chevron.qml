// The chevron after a label whose control opens something: a menu, a list or a section.
import QtQuick

Text {
    // Either the shared model or an explicit expand glyph (for dialog scenes).
    property var m: null
    property string glyph: ""
    visible: Look.hasIcons && text !== ""
    text: glyph !== "" ? glyph : (m ? m.glyphs.expand : "")
    textFormat: Text.PlainText
    font.family: Look.t.iconFont
    font.pixelSize: Look.fsCaption
    color: Look.t.text_muted
}
