export default {
  server: { proxy: { "/api": "http://127.0.0.1:8000" } },
  build: {
    rollupOptions: {
      output: {
        manualChunks: {
          math: ["katex", "remark-math", "rehype-katex"],
          charts: ["recharts"],
          markdown: ["react-markdown"],
        },
      },
    },
  },
};
