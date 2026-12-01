# Workspace UI overhaul

The release baseline is 99595c1. Streamlit renders authentication and staff screens and mounts a shadow-root HTML workspace. Its hash router serves Story, Dashboard, History, Recording guide, Voice lab, Study results and Results. Exit demo ends a session. Canvas paints acoustic traces and SVG paints the motor report. Existing model outputs, routes and access decisions are inputs to the presentation.

The gateway supplied the mint, teal-black and fog-white palette. The previous workspace, editorial, motor, journey and account styles disagreed on theme, heading scale, gutters, buttons and plot fills. The four workspace CSS sources totaled 39,523 bytes and the three JavaScript sources totaled 57,131 bytes before this change. The gateway added 7,085 CSS and 3,647 JS bytes.

Browser captures go in [ui-screenshots](ui-screenshots/) which points to the project’s private Runtime Images directory. Staff workflows require authorized access. The Raspberry Pi integration remains pending.
