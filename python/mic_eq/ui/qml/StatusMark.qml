// The mark beside a status line or health chip, drawn in shapes so no font can turn it into a box.
// Default (`badge: false`): a check for "ok", a bar over a dot for "warn", a cross for "bad",
// a dot over a bar for "info", else a dash. Badge mode (`badge: true`): a check disc for "ok",
// a triangle with "!" for "warn", a disc with "!" for "bad", else a ring. The words carry the meaning.
pragma ComponentBehavior: Bound
import QtQuick

Item {
    id: statusMark
    property string state_: ""
    property color color: Look.t.text_muted
    property bool badge: false
    readonly property int markSize: badge ? 14 : Math.max(12, Math.round(Look.fsCaption * 1.1))
    implicitWidth: markSize
    implicitHeight: markSize
    Accessible.ignored: true
    Item {
        visible: !statusMark.badge
        width: 12
        height: 12
        anchors.centerIn: parent
        scale: statusMark.markSize / 12
        // The check: an L turned on its side.
        Item {
            objectName: "checkShape"
            visible: statusMark.state_ === "ok"
            anchors.centerIn: parent
            anchors.verticalCenterOffset: -1
            width: 10
            height: 5
            rotation: -45
            Rectangle { width: 2; height: 5; radius: 1; color: statusMark.color }
            Rectangle { y: 3; width: 10; height: 2; radius: 1; color: statusMark.color }
        }
        // Exclamation mark for warnings: bar over dot.
        Item {
            objectName: "warnShape"
            visible: statusMark.state_ === "warn"
            anchors.fill: parent
            Rectangle { x: 5; y: 0; width: 2; height: 8; radius: 1; color: statusMark.color }
            Rectangle { x: 5; y: 10; width: 2; height: 2; radius: 1; color: statusMark.color }
        }
        // Information mark: dot over bar.
        Item {
            objectName: "infoShape"
            visible: statusMark.state_ === "info"
            anchors.fill: parent
            Rectangle { x: 5; y: 0; width: 2; height: 2; radius: 1; color: statusMark.color }
            Rectangle { x: 5; y: 4; width: 2; height: 8; radius: 1; color: statusMark.color }
        }
        // Cross for errors.
        Item {
            objectName: "badShape"
            visible: statusMark.state_ === "bad"
            anchors.fill: parent
            Repeater {
                model: [45, -45]
                delegate: Rectangle {
                    required property int modelData
                    anchors.centerIn: parent
                    width: 11
                    height: 2
                    radius: 1
                    rotation: modelData
                    color: statusMark.color
                }
            }
        }
        // Dash for idle or unknown states.
        Rectangle {
            objectName: "idleShape"
            visible: statusMark.state_ !== "ok" && statusMark.state_ !== "warn"
                     && statusMark.state_ !== "bad" && statusMark.state_ !== "info"
            anchors.centerIn: parent
            width: 11
            height: 2
            radius: 1
            color: statusMark.color
        }
    }
    Canvas {
        id: badgeCanvas
        objectName: "badgeCanvas"
        visible: statusMark.badge
        anchors.fill: parent
        onVisibleChanged: if (visible) requestPaint()
        onWidthChanged: if (visible) requestPaint()
        onHeightChanged: if (visible) requestPaint()
        // The badge is drawn in theme colours and state, so either changing draws it again.
        Connections {
            target: Look
            function onTChanged() { if (badgeCanvas.visible) badgeCanvas.requestPaint() }
        }
        Connections {
            target: statusMark
            function onState_Changed() { if (badgeCanvas.visible) badgeCanvas.requestPaint() }
        }
        onPaint: {
            if (!visible || width <= 0 || height <= 0)
                return
            const ctx = getContext("2d")
            const s = width
            const ink = Look.t.app_surface
            const level = statusMark.state_
            ctx.reset()
            ctx.lineCap = "round"
            ctx.lineJoin = "round"
            if (level === "ok" || level === "bad") {
                ctx.fillStyle = level === "ok" ? Look.t.status_ok_dot : Look.t.status_bad_text
                ctx.beginPath()
                ctx.arc(s / 2, s / 2, s / 2, 0, 2 * Math.PI)
                ctx.fill()
            } else if (level === "warn") {
                ctx.fillStyle = Look.t.status_warn_border
                ctx.beginPath()
                ctx.moveTo(s / 2, 0.04 * s)
                ctx.lineTo(0.98 * s, 0.92 * s)
                ctx.lineTo(0.02 * s, 0.92 * s)
                ctx.closePath()
                ctx.fill()
            } else {
                ctx.strokeStyle = Look.t.text_dim
                ctx.lineWidth = 2
                ctx.beginPath()
                ctx.arc(s / 2, s / 2, s / 2 - 1, 0, 2 * Math.PI)
                ctx.stroke()
                return
            }
            ctx.strokeStyle = ink
            ctx.lineWidth = Math.max(1.4, s / 9)
            ctx.beginPath()
            if (level === "ok") {
                ctx.moveTo(0.24 * s, 0.52 * s)
                ctx.lineTo(0.42 * s, 0.70 * s)
                ctx.lineTo(0.78 * s, 0.30 * s)
                ctx.stroke()
                return
            }
            const top = level === "warn" ? 0.36 : 0.24
            ctx.moveTo(s / 2, top * s)
            ctx.lineTo(s / 2, (top + 0.28) * s)
            ctx.stroke()
            ctx.fillStyle = ink
            ctx.beginPath()
            ctx.arc(s / 2, (top + 0.44) * s, ctx.lineWidth * 0.6, 0, 2 * Math.PI)
            ctx.fill()
        }
    }
}
