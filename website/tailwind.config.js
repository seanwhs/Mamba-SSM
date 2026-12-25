/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        ink: {
          950: '#0b1220',
          900: '#101a2e',
          800: '#1a2942',
          700: '#27395c',
        },
        signal: {
          DEFAULT: '#22d3ee',
          soft: '#67e8f9',
        },
        pulse: {
          DEFAULT: '#a78bfa',
        },
        ambery: {
          DEFAULT: '#fbbf24',
        },
      },
      fontFamily: {
        sans: ['system-ui', '-apple-system', 'Segoe UI', 'Roboto', 'Helvetica Neue', 'Arial', 'sans-serif'],
        mono: ['ui-monospace', 'SFMono-Regular', 'Menlo', 'Consolas', 'Liberation Mono', 'monospace'],
      },
    },
  },
  plugins: [],
}
