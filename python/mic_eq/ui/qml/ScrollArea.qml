// A Flickable that scrolls from the keyboard and keeps the control with the keyboard focus in
// view; the page of a window and the page of a dialog share it. Keys the focused control did not
// take scroll it: the arrows by a few lines, Page Up and Page Down by a screen, Home and End to
// the ends. Ctrl, Alt and Meta leave a key to shortcuts, and a text field keeps the arrows and
// Home and End for its cursor. Scrolling it from code glides (GlideY); at the ends a drag or a
// flick stretches past and springs back. Content dissolves under an edge it has scrolled past.
import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Effects

Flickable {
    id: area
    // The item whose descendants are kept in view when one of them takes the focus.
    property Item followed
    // Off while something else, such as a pointer press, is placing the page.
    property bool following: true
    // What assistive technology calls the scroll bar.
    property string scrollName
    // The surface the content lies on, which an edge fades into when alpha masking is unavailable.
    property color edgeColor: Look.t.pane_surface
    property color topEdgeColor: edgeColor
    property color bottomEdgeColor: edgeColor
    // Dissolve the scrolled content's own alpha at the edges so gradients, sheens and glass behind
    // it show through cleanly; off when a page paints an opaque ground inside the Flickable.
    property bool maskEdges: true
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
    // Avoid a full-viewport offscreen layer + MultiEffect pass over live painted items; use the
    // existing edge-fade gradient overlay below instead while keeping layer.effect configured.
    readonly property bool useAlphaMask: false
    // True while a scroll from code is gliding to its place.
    readonly property bool gliding: glide.moving
    layer.enabled: useAlphaMask
    layer.effect: MultiEffect {
        objectName: "scrollEdgeEffect"
        maskEnabled: true
        maskSource: edgeMask
        // In Qt MultiEffect, maskThresholdMin 0.5 with maskSpreadAtMin 1.0 maps alpha 0..1 linearly.
        maskThresholdMin: 0.5
        maskSpreadAtMin: 1.0
    }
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
    boundsBehavior: Look.reducedMotion ? Flickable.StopAtBounds : Flickable.DragAndOvershootBounds
    // A page that fits has nothing to stretch.
    flickableDirection: Flickable.AutoFlickIfNeeded
    clip: true
    GlideY {
        id: glide
        view: area
    }
    // A wheel turn against a boundary emits no movementStarted, so catch it here to end a glide.
    WheelHandler {
        enabled: glide.moving && (area.atYBeginning || area.atYEnd)
        target: null
        acceptedDevices: PointerDevice.AllDevices
        onWheel: event => {
            event.accepted = false
            glide.stop()
        }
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
    // Alpha mask for the viewport: top and bottom fade the scrolled content cleanly into whatever
    // gradient, sheen or glass lies behind the scroll area, while the scroll bar stays solid.
    Item {
        id: edgeMask
        parent: area
        width: area.width
        height: area.height
        visible: false
        layer.enabled: area.useAlphaMask
        readonly property real contentW: area.width - (area.contentHeight > area.height ? bar.width : 0)
        Rectangle {
            x: 0
            y: 0
            width: edgeMask.contentW
            height: Math.min(area.edgeFade, edgeMask.height / 2)
            gradient: Gradient {
                GradientStop { position: 0; color: Qt.rgba(1, 1, 1, 1 - area.topShade) }
                GradientStop { position: 1; color: Qt.rgba(1, 1, 1, 1) }
            }
        }
        Rectangle {
            x: 0
            y: Math.min(area.edgeFade, edgeMask.height / 2)
            width: edgeMask.contentW
            height: Math.max(0, edgeMask.height - 2 * Math.min(area.edgeFade, edgeMask.height / 2))
            color: "white"
        }
        Rectangle {
            x: 0
            y: edgeMask.height - Math.min(area.edgeFade, edgeMask.height / 2)
            width: edgeMask.contentW
            height: Math.min(area.edgeFade, edgeMask.height / 2)
            gradient: Gradient {
                GradientStop { position: 0; color: Qt.rgba(1, 1, 1, 1) }
                GradientStop { position: 1; color: Qt.rgba(1, 1, 1, 1 - area.bottomShade) }
            }
        }
        Rectangle {
            x: edgeMask.contentW
            y: 0
            width: Math.max(0, edgeMask.width - edgeMask.contentW)
            height: edgeMask.height
            color: "white"
        }
    }
    // One edge of the viewport. When alpha masking is active it fades the content directly; on the
    // software renderer or an opaque-ground page the gradient overlays edgeColor; under reduced
    // transparency or high contrast a hairline marks the edge. It takes no input.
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
            id: fadeRect
            visible: !area.solidEdges
            anchors.fill: parent
            opacity: area.useAlphaMask ? 0 : edge.shade * 0.96
            readonly property color edgeFill: edge.atTop ? area.topEdgeColor : area.bottomEdgeColor
            gradient: Gradient {
                GradientStop { position: 0.0; color: edge.atTop ? fadeRect.edgeFill : Qt.alpha(fadeRect.edgeFill, 0) }
                GradientStop { position: edge.atTop ? 0.42 : 0.58; color: Qt.alpha(fadeRect.edgeFill, 0.58) }
                GradientStop { position: 1.0; color: edge.atTop ? Qt.alpha(fadeRect.edgeFill, 0) : fadeRect.edgeFill }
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
