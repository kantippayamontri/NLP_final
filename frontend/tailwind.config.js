/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  darkMode: "class",
  theme: {
    extend: {
      colors: {
        "surface-container-highest": "#dce2f3",
        "on-secondary": "#ffffff",
        "inverse-on-surface": "#ebf1ff",
        "tertiary-fixed-dim": "#62df7d",
        "primary-fixed": "#dbe1ff",
        "inverse-primary": "#b4c5ff",
        "background": "#f9f9ff",
        "on-surface": "#151c27",
        "on-primary-container": "#eeefff",
        "on-background": "#151c27",
        "tertiary-container": "#007f36",
        "on-secondary-fixed-variant": "#3e4853",
        "error-container": "#ffdad6",
        "on-primary": "#ffffff",
        "on-tertiary-fixed-variant": "#005320",
        "primary-fixed-dim": "#b4c5ff",
        "on-surface-variant": "#434655",
        "on-error-container": "#93000a",
        "surface-container": "#e7eefe",
        "primary-container": "#2563eb",
        "secondary-fixed": "#d9e3f1",
        "outline-variant": "#c3c6d7",
        "inverse-surface": "#2a313d",
        "outline": "#737686",
        "surface-container-lowest": "#ffffff",
        "error": "#ba1a1a",
        "surface": "#f9f9ff",
        "primary": "#004ac6",
        "on-tertiary": "#ffffff",
        "on-primary-fixed": "#00174b",
        "tertiary": "#006329",
        "secondary-fixed-dim": "#bdc7d5",
        "surface-tint": "#0053db",
        "surface-bright": "#f9f9ff",
        "surface-variant": "#dce2f3",
        "surface-container-low": "#f0f3ff",
        "secondary-container": "#d9e3f1",
        "on-secondary-fixed": "#121d26",
        "on-secondary-container": "#5b6571",
        "surface-dim": "#d3daea",
        "surface-container-high": "#e2e8f8",
        "on-primary-fixed-variant": "#003ea8",
        "on-tertiary-fixed": "#002109",
        "tertiary-fixed": "#7ffc97",
        "secondary": "#555f6b",
        "on-tertiary-container": "#c7ffca",
        "on-error": "#ffffff",
        // Dark theme tokens from the designTheme MD
        dark: {
          background: "#131314",
          surface: "#131314",
          "surface-raised": "#1a1f26",
          primary: "#c4c6cf",
          secondary: "#c2c7d0",
          border: "#2d3748",
          accent1: "#00f0ff", // Neon Cyan
          accent2: "#ffb700", // Amber
        }
      },
      borderRadius: {
        "DEFAULT": "0.25rem",
        "lg": "0.5rem",
        "xl": "0.75rem",
        "full": "9999px"
      },
      spacing: {
        "gutter": "16px",
        "panel-margin": "12px",
        "lg": "24px",
        "base": "4px",
        "md": "16px",
        "xs": "4px",
        "xl": "32px",
        "sm": "8px"
      },
      fontFamily: {
        "display-lg": ["Inter", "sans-serif"],
        "body-sm": ["Inter", "sans-serif"],
        "title-sm": ["Inter", "sans-serif"],
        "mono-code": ["JetBrains Mono", "monospace"],
        "headline-md": ["Inter", "sans-serif"],
        "mono-label": ["JetBrains Mono", "monospace"],
        "body-md": ["Inter", "sans-serif"]
      },
      fontSize: {
        "display-lg": ["32px", { lineHeight: "40px", letterSpacing: "-0.02em", fontWeight: "600" }],
        "body-sm": ["13px", { lineHeight: "18px", fontWeight: "400" }],
        "title-sm": ["16px", { lineHeight: "24px", fontWeight: "500" }],
        "mono-code": ["13px", { lineHeight: "20px", fontWeight: "400" }],
        "headline-md": ["24px", { lineHeight: "32px", letterSpacing: "-0.01em", fontWeight: "600" }],
        "mono-label": ["11px", { lineHeight: "16px", letterSpacing: "0.02em", fontWeight: "500" }],
        "body-md": ["14px", { lineHeight: "20px", fontWeight: "400" }]
      }
    },
  },
  plugins: [],
}
