// What the controls of the main window share besides the look: the one tooltip, and the menus
// that open under their button. Main.qml hands over the tooltip, the menu and the state of the
// pointer.
pragma Singleton
import QtQuick

QtObject {
    id: scene
    // The one tooltip, so long help text wraps and matches the theme.
    property Tip tip: null
    // The one menu a button opens.
    property ActionMenuPopup menu: null
    // True while a pointer button is down anywhere in the scene.
    property bool pressing: false
    // When the last tooltip closed, and whichever declarative Tip is currently visible;
    // the next one opens at once if it follows within 600 ms or hands off directly from an open tip.
    property double tipClosedAt: 0
    property Tip openTip: null

    // A tip asked for by a click or key opens at once and goes away by itself.
    function showTip(item, text, asked) {
        if (!tip || text === "" || (pressing && !asked))
            return
        tip.parent = item
        tip.text = text
        tip.delay = asked || Date.now() - tipClosedAt < 600 ? 0 : 500
        tip.timeout = asked ? 10000 : -1
        tip.open()
    }

    function hideTip(item) {
        if (tip && tip.parent === item)
            tip.close()
    }

    // The hint of a status line: its text when the line cuts it off, then its help.
    function hintFor(label, toolTip) {
        return [label.truncated ? label.text : "", toolTip].filter(t => t !== "").join("\n\n")
    }

    // Menus that belong to a button open under it, also from the keyboard.
    function press(item, proxy) {
        if (proxy.menu && proxy.enabled) {
            if (menu)
                menu.openUnder(item, proxy.menu)
        } else {
            proxy.click()
        }
    }
}
