// A stage's switch on its sidebar row; the same model as the switch on the stage card. Its name
// is that switch's too, so the description says which of the two this is.
import QtQuick

Toggle {
    Accessible.description: ["In the signal chain", proxy ? proxy.toolTip : ""].filter(part => part !== "").join(". ")
}
