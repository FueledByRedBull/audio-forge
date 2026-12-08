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
    // 0 while closed and 1 while open; the panel slides in by it, on a spring that a reversal
    // takes over mid-flight. Under reduced motion the panel does not slide: it fades where it
    // stands and leaves once it is clear.
    property real progress: open || (Look.reducedMotion && opacity > 0) ? 1 : 0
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
    opacity: open ? 1 : 0
    visible: open || opacity > 0
    // Release pointer input as soon as the drawer starts closing while keeping hidden AT enabled state.
    enabled: open || !visible
    backdrop: docked ? null : pane
    backdropRect: Qt.rect(x + slide.x - pane.x, y - pane.y, width, height)
    materialize: Look.reducedMotion ? opacity : progress
    transform: Translate { id: slide; x: (1 - inspector.progress) * inspector.travel }
    Accessible.role: Accessible.Grouping
    Accessible.name: panel ? panel.card.name + " inspector" : ""
    Behavior on progress {
        enabled: !Look.reducedMotion
        SpringAnimation {
            objectName: "inspectorSpring"
            spring: Look.t.springPanel.spring
            damping: Look.t.springPanel.damping
            mass: Look.t.springPanel.mass
            epsilon: Look.t.springPanel.epsilon
        }
    }
    // A reversal fades on from the current opacity, on the curve of the way it is now going.
    Behavior on opacity {
        id: fade
        NumberAnimation {
            objectName: "inspectorFade"
            duration: fade.targetValue > 0 ? Look.t.motionPanelOpen : Look.t.motionPanelClose
            easing.type: Easing.BezierSpline
            easing.bezierCurve: fade.targetValue > 0 ? Look.t.easePanelOpen : Look.t.easePanelClose
        }
    }
    // Every panel stays alive, so a stage keeps its open sections; only the current one shows.
    // Switching stages cross-fades them, with the incoming one on top to take the pointer.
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
                surface: inspector.fill
                anchors.fill: parent
                z: current ? 1 : 0
                // The outgoing stage stays visible while it fades, but takes no input. Hidden
                // stages keep their own enabled state, which assistive technology reports.
                enabled: current || opacity === 0
                opacity: current ? 1 : 0
                // Shown at once when current, so focus can land in it before its first frame.
                visible: current || opacity > 0
                onCloseRequested: reason => inspector.closeRequested(reason)
                Behavior on opacity {
                    NumberAnimation { duration: Look.t.motionCrossfade; easing.type: Easing.OutCubic }
                }
            }
        }
    }
}
