export default function (component) {
  const group = component.parentElement.querySelector("fieldset");
  const digits = [...group.querySelectorAll("input")];
  const notify = group.querySelector("output");
  function complete() {
    if (digits.every(input => /^\d$/.test(input.value))) {
      const code = digits.map(input => input.value).join("");
      notify.textContent = "Verifying code…";
      digits.forEach(input => { input.value = ""; });
      component.setTriggerValue("code", code);
    }
  }
  digits.forEach((input, i) => {
    input.oninput = () => {
      const values = input.value.replace(/\D/g, "").slice(0, 6 - i);
      input.value = "";
      [...values].forEach((value, offset) => { digits[i + offset].value = value; });
      digits[Math.min(5, i + values.length)].focus();
      complete();
    };
    input.onpaste = event => {
      event.preventDefault();
      input.value = event.clipboardData.getData("text");
      input.oninput();
    };
    input.onkeydown = event => {
      if (event.key === "Backspace" && !input.value && i > 0) {
        event.preventDefault();
        digits[i - 1].value = "";
        digits[i - 1].focus();
      }
    };
    input.onfocus = () => input.select();
  });
}
