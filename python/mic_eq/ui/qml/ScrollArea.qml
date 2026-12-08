// A Flickable that scrolls from the keyboard and keeps the control with the keyboard focus in
// view; the page of a window and the page of a dialog share it. Keys the focused control did not
// take scroll it: the arrows by a few lines, Page Up and Page Down by a screen, Home and End to
// the ends. Ctrl, Alt and Meta leave a key to shortcuts, and a text field keeps the arrows and
// Home and End for its cursor. Scrolling it from code glides (GlideY); at the ends a drag or a
// flick stretches past and springs back. Content dissolves under an edge it has scrolled past.
import QtQuick
import QtQuick.Controls.Basic

Flickable {
    id: area
    // The item whose descendants are kept in view when one of them takes the focus.
    property Item followed
    // Off while something else, such as a pointer press, is placing the page.
    property bool following: true
    // What assistive technology calls the scroll bar.
    property string scrollName
    // The surface the content lies on, which an edge fades into.
    property color edgeColor: Look.t.pane_surface
    // Under reduced transparency or a contrast theme an edge is a hairline instead of a fade; off
    // where the layout around the page already draws one.
    property bool edgeDividers: true
    // How far from an edge the content dissolves, and the room a followed control keeps from it.
    readonly property int edgeFade: 20
    readonly property int focusMargin: edgeFade + 4
    readonly property bool solidEdges: Look.t.reducedTransparency || Look.t.highContrast
    // How far the content is scrolled past each edge, up to the fade length, as 0 to 1.
    readonly property real topShade: Math.min(1, Math.max(0, contentY) / edgeFade)
    readonly property real bottomShade: Math.min(1, Math.max(0, maxY - contentY) / edgeFade)
    // True while a scroll from code is gliding to its place.
    readonly property bool gliding: glide.moving
    ScrollBar.vertical: ScrollBar {
        id: bar
        Accessible.name: area.scrollName
        policy: area.contentHeight > area.height ? ScrollBar.AlwaysOn : ScrollBar.AlwaysOff
        contentItem: Rectangle {
            implicitWidth: 6
            radius: 3
            color: bar.pressed || bar.hovered ? Look.t.text_muted : Look.t.control_edge
        }
    }
    readonly property real lineStep: Look.fsBody * 3
    readonly property real maxY: Math.max(0, contentHeight - height)
    boundsBehavior: Flickable.DragAndOvershootBounds
    // A page that fits has nothing to stretch.
    flickableDirection: Flickable.AutoFlickIfNeeded
    clip: true
    GlideY {
        id: glide
        view: area
    }
    Connections {
        target: bar
        function onPressedChanged() {
            if (bar.pressed)
                glide.stop()
        }
    }
    function scrollTo(y) {
        glide.to(Math.max(0, Math.min(maxY, y)))
    }
    function targetFor(key, typing) {
        const from = glide.destination
        switch (key) {
        case Qt.Key_PageUp: return from - height
        case Qt.Key_PageDown: return from + height
        }
        if (typing)
            return undefined
        switch (key) {
        case Qt.Key_Up: return from - lineStep
        case Qt.Key_Down: return from + lineStep
        case Qt.Key_Home: return 0
        case Qt.Key_End: return maxY
        }
        return undefined
    }
    Keys.onPressed: event => {
        const typing = (focusItem as TextInput) !== null || (focusItem as TextEdit) !== null
        const target = targetFor(event.key, typing)
        const shortcut = event.modifiers & (Qt.ControlModifier | Qt.AltModifier | Qt.MetaModifier)
        if (target === undefined || shortcut)
            return
        scrollTo(target)
        event.accepted = true
    }
    readonly property Item focusItem: Window.activeFocusItem
    onFocusItemChanged: {
        const item = focusItem
        let inside = false
        for (let p = item; p && !inside; p = p.parent)
            inside = p === followed
        if (!inside || !visible || !following)
            return
        const top = item.mapToItem(contentItem, 0, 0).y
        const from = glide.destination
        if (top < from + focusMargin)
            scrollTo(top - focusMargin)
        else if (top + item.height > from + height - focusMargin)
            scrollTo(top + item.height - height + focusMargin)
    }
    // One edge of the viewport. The content fades into the surface, and a hairline marks the
    // edge where the surface is not to be matched; either shows only while content has gone
    // past the edge. It sits above the content and takes no input.
    component Edge: Item {
        id: edge
        required property bool atTop
        required property real shade
        parent: area
        z: 1
        y: atTop ? 0 : area.height - height
        width: area.width - (area.contentHeight > area.height ? bar.width : 0)
        height: area.edgeFade
        visible: shade > 0
        Rectangle {
            visible: !area.solidEdges
            anchors.fill: parent
            opacity: edge.shade
            gradient: Gradient {
                GradientStop { position: 0; color: edge.atTop ? area.edgeColor : Qt.alpha(area.edgeColor, 0) }
                GradientStop { position: 1; color: edge.atTop ? Qt.alpha(area.edgeColor, 0) : area.edgeColor }
            }
        }
        Rectangle {
            visible: area.solidEdges && area.edgeDividers
            width: parent.width
            height: 1
            y: edge.atTop ? 0 : parent.height - 1
            color: Look.t.border_strong
        }
    }
    Edge { objectName: "topEdge"; atTop: true; shade: area.topShade }
    Edge { objectName: "bottomEdge"; atTop: false; shade: area.bottomShade }
}
