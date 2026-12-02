// The inspector: one stage card at a time, on glass at the right under the toolbar. A wide
// window gives it a rail of its own (Main.qml makes room); a narrower one lays it over the pane.
pragma ComponentBehavior: Bound
import QtQuick
import AudioForge

GlassPanel {
    id: inspector
    // The shared model and the bridge, for the cards.
    required property var m
    required property QuickBridge ui
    // Whether a stage is being inspected, and whether the window has a rail for it.
    required property bool open
    required property bool docked
    // The room around the panel, and the line it hangs from (the toolbar's bottom edge).
    required property int gap
    required property real topEdge
    // The pane the glass shows through when the panel lies over it.
    required property Item pane
    // The panel asks to be closed, and why focus should move (a Qt focus reason).
    signal closeRequested(int reason)
    // 0 while closed and 1 while open; the panel slides in by it.
    property real progress: 0
    readonly property real travel: width + 2 * gap
    readonly property InspectorPanel panel: panelFor(m.inspector.stageKey)
    function panelFor(key) {
        for (let i = 0; i < inspectorPanels.count; ++i) {
            const card = inspectorPanels.itemAt(i) as InspectorPanel
            if (card?.card?.key === key)
                return card
        }
        return null
    }
    objectName: "inspector"
    width: 400
    x: parent.width - width - gap
    y: topEdge + gap
    height: parent.height - y - gap
    opacity: 0
    visible: open || opacity > 0
    backdrop: docked ? null : pane
    backdropRect: Qt.rect(x + slide.x - pane.x, y - pane.y, width, height)
    transform: Translate { id: slide; x: (1 - inspector.progress) * inspector.travel }
    Accessible.role: Accessible.Grouping
    Accessible.name: panel ? panel.card.name + " inspector" : ""
    states: State {
        name: "open"
        when: inspector.open
        PropertyChanges { inspector.progress: 1; inspector.opacity: 1 }
    }
    // Under reduced motion the panel does not slide; it only fades.
    transitions: [
        Transition {
            to: "open"
            NumberAnimation {
                objectName: "inspectorOpenMove"
                property: "progress"
                duration: Look.movement(Look.t.motionPanelOpen)
                easing.type: Easing.BezierSpline
                easing.bezierCurve: Look.t.easePanelOpen
            }
            NumberAnimation {
                objectName: "inspectorOpenFade"
                property: "opacity"
                duration: Look.t.motionPanelOpen
                easing.type: Easing.BezierSpline
                easing.bezierCurve: Look.t.easePanelOpen
            }
        },
        // The panel stays in place while it fades, then leaves.
        Transition {
            from: "open"
            enabled: Look.reducedMotion
            SequentialAnimation {
                NumberAnimation {
                    objectName: "inspectorReducedCloseFade"
                    property: "opacity"
                    duration: Look.t.motionPanelClose
                    easing.type: Easing.BezierSpline
                    easing.bezierCurve: Look.t.easePanelClose
                }
                PropertyAction { property: "progress" }
            }
        },
        Transition {
            from: "open"
            enabled: !Look.reducedMotion
            NumberAnimation {
                objectName: "inspectorCloseMove"
                property: "progress"
                duration: Look.movement(Look.t.motionPanelClose)
                easing.type: Easing.BezierSpline
                easing.bezierCurve: Look.t.easePanelClose
            }
            NumberAnimation {
                objectName: "inspectorCloseFade"
                property: "opacity"
                duration: Look.t.motionPanelClose
                easing.type: Easing.BezierSpline
                easing.bezierCurve: Look.t.easePanelClose
            }
        }
    ]
    // Every panel stays alive, so a stage keeps its open sections; only the current one shows.
    Item {
        objectName: "inspectorStack"
        anchors.fill: parent
        Repeater {
            id: inspectorPanels
            model: inspector.m.sidebar.chain.filter(row => !!row.card).map(row => row.card)
            delegate: InspectorPanel {
                readonly property bool current: card.key === inspector.m.inspector.stageKey
                m: inspector.m
                ui: inspector.ui
                anchors.fill: parent
                visible: current
                onCurrentChanged: if (current) crossfade.restart()
                onCloseRequested: reason => inspector.closeRequested(reason)
                FadeIn on opacity { id: crossfade; duration: Look.t.motionCrossfade }
            }
        }
    }
}
