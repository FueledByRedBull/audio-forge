// The chevron after a label whose control opens something: a menu, a list or a section.
import QtQuick

Text {
    // The shared model, for the glyph.
    required property var m
    visible: Look.hasIcons
    text: m.glyphs.expand
    textFormat: Text.PlainText
    font.family: Look.t.iconFont
    font.pixelSize: Look.fsCaption
    color: Look.t.text_muted
}
