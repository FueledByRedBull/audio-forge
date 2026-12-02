// The mark beside a status line, drawn in shapes so no font can turn it into a box: a check
// for "ok", a bar over a dot for "warn", a cross for "bad", else a dash. The words carry the meaning.
pragma ComponentBehavior: Bound
import QtQuick

Item {
    id: statusMark
    property string state_: ""
    property color color: Look.t.text_muted
    implicitWidth: 12
    implicitHeight: 12
    Accessible.ignored: true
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
    Rectangle {
        visible: statusMark.state_ === "warn"
        x: 5
        y: 0
        width: 2
        height: 8
        radius: 1
        color: statusMark.color
    }
    Rectangle {
        visible: statusMark.state_ === "warn"
        x: 5
        y: 10
        width: 2
        height: 2
        radius: 1
        color: statusMark.color
    }
    Repeater {
        model: statusMark.state_ === "bad" ? [45, -45]
             : statusMark.state_ !== "ok" && statusMark.state_ !== "warn" ? [0] : []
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
