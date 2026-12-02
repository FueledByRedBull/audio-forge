// What the controls of the main window share besides the look: the one tooltip, and the menus
// that open under their button. Main.qml hands over the tooltip and the state of the pointer.
pragma Singleton
import QtQuick

QtObject {
    id: scene
    // The one tooltip, so long help text wraps and matches the theme.
    property Tip tip: null
    // True while a pointer button is down anywhere in the scene.
    property bool pressing: false
    // When the last tooltip closed; the next one opens at once if it follows closely.
    property double tipClosedAt: 0

    // A tip asked for by a click or key opens at once and goes away by itself.
    function showTip(item, text, asked) {
        if (text === "" || (pressing && !asked))
            return
        tip.parent = item
        tip.text = text
        tip.delay = asked || Date.now() - tipClosedAt < 600 ? 0 : 500
        tip.timeout = asked ? 10000 : -1
        tip.open()
    }

    function hideTip(item) {
        if (tip.parent === item)
            tip.close()
    }

    // The hint of a status line: its text when the line cuts it off, then its help.
    function hintFor(label, toolTip) {
        return [label.truncated ? label.text : "", toolTip].filter(t => t !== "").join("\n\n")
    }

    // Menus that belong to a button open under it, also from the keyboard.
    function press(item, proxy) {
        const below = item.mapToGlobal(0, item.height + 4)
        proxy.clickAt(below.x, below.y)
    }
}
