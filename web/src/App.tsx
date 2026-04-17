import { Link, Route, Routes } from "react-router-dom";
import AnnotatePage from "./pages/AnnotatePage";
import DemoPage from "./pages/DemoPage";

export default function App() {
  return (
    <div className="app-shell">
      <header className="top-bar">
        <span className="brand">Squat Lab</span>
        <nav>
          <Link to="/">Annotate</Link>
          <Link to="/demo">Analyze</Link>
        </nav>
      </header>
      <main className="main">
        <Routes>
          <Route path="/" element={<AnnotatePage />} />
          <Route path="/demo" element={<DemoPage />} />
        </Routes>
      </main>
    </div>
  );
}
