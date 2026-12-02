// A ChoiceBox on a shared command (`proxy`), with its help on hover and focus.
import QtQuick

ChoiceBox {
    id: picker
    // The shared model, for the expand glyph.
    required property var m
    property var proxy
    model: proxy ? proxy.items : []
    currentIndex: proxy ? proxy.index : -1
    enabled: proxy ? proxy.enabled : false
    onActivated: index => proxy.setIndex(index)
    // Replacing the model resets the index; read it again afterwards.
    onModelChanged: currentIndex = Qt.binding(() => proxy ? proxy.index : -1)
    label: proxy ? proxy.name : ""
    Accessible.description: proxy ? proxy.toolTip : ""
    prompting: currentIndex < 0 && !!proxy
    prompt: proxy ? (proxy.placeholder ?? "") : ""
    expandGlyph: m.glyphs.expand
    // A name cut short by a narrow window is shown whole in the tooltip.
    Hint {
        text: {
            const tip = picker.proxy ? picker.proxy.toolTip : ""
            return picker.shown.truncated ? picker.shown.text + (tip !== "" ? "\n" + tip : "") : tip
        }
    }
}
