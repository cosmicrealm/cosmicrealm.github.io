(function () {
  var root = document.documentElement;
  var stored = null;
  var setting = "light";
  try {
    stored = localStorage.getItem("theme");
  } catch (error) {
    stored = null;
  }
  if (stored === "light" || stored === "dark") setting = stored;
  root.setAttribute("data-theme", setting);
  root.setAttribute("data-theme-setting", setting);
}());
