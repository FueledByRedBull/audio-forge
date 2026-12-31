// The one focus indicator: a ring that hover never draws. `outset` is how far it sits outside
// the control; a negative value draws it inside.
import QtQuick
import QtQuick.Templates as T

Rectangle {
    property T.Control control
    property int outset: 3
    readonly property real _parentRadius: parent && parent.radius !== undefined ? Number(parent.radius) : -1
    anchors.fill: parent
    anchors.margins: -outset
    radius: _parentRadius >= 0 ? Math.max(0, _parentRadius + outset)
          : (height / 2 < 9 ? height / 2 : 9)
    color: "transparent"
    border.width: 2
    border.color: Look.t.focus_ring
    visible: control ? control.visualFocus : false
}
