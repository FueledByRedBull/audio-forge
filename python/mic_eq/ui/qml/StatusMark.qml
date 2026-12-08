// The mark beside a status line, drawn in shapes so no font can turn it into a box: a check
// for "ok", a bar over a dot for "warn", a cross for "bad", a dot over a bar for "info",
// else a dash. The words carry the meaning.
pragma ComponentBehavior: Bound
import QtQuick

Item {
    id: statusMark
    property string state_: ""
    property color color: Look.t.text_muted
    readonly property int markSize: Math.max(12, Math.round(Look.fsCaption * 1.1))
    implicitWidth: markSize
    implicitHeight: markSize
    Accessible.ignored: true
    Item {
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
}
