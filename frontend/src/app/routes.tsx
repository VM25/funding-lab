/* Routes. Each view is loaded on demand. "/_system" is a hidden reference page, not in navigation. */
import { lazy } from "react";
import { createBrowserRouter } from "react-router";
import { RootError } from "./ErrorBoundary";
import { Layout } from "./Layout";

const Overview = lazy(() => import("../views/overview"));
const Funding = lazy(() => import("../views/funding"));
const Counterparty = lazy(() => import("../views/counterparty"));
const Collateral = lazy(() => import("../views/collateral"));
const Stress = lazy(() => import("../views/stress"));
const ReverseStress = lazy(() => import("../views/reverse"));
const Methodology = lazy(() => import("../views/methodology"));
const System = lazy(() => import("../views/system"));
const NotFound = lazy(() => import("../views/not-found"));

export const router = createBrowserRouter([
  {
    element: <Layout />,
    errorElement: <RootError />,
    children: [
      { path: "/", element: <Overview /> },
      { path: "/funding", element: <Funding /> },
      { path: "/counterparty", element: <Counterparty /> },
      { path: "/collateral", element: <Collateral /> },
      { path: "/stress", element: <Stress /> },
      { path: "/reverse-stress", element: <ReverseStress /> },
      { path: "/methodology", element: <Methodology /> },
      { path: "/_system", element: <System /> },
      { path: "*", element: <NotFound /> },
    ],
  },
]);
