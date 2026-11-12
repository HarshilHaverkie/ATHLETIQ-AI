/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        brand: {
          navy: '#172554',
          blue: '#3B82F6',
          white: '#FFFFFF',
        },
      },
    },
  },
  plugins: [],
}

