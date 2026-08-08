// Custom JavaScript for Interactive UI Enhancements
document.addEventListener('DOMContentLoaded', (event) => {
    console.log("Yangon UV Index Dashboard Custom JS Loaded.");
    
    // Smooth fade-in effect for elements on load
    const animatedElements = document.querySelectorAll('.stMetric, .uv-card, .guideline-box');
    animatedElements.forEach((el, index) => {
        el.style.opacity = '0';
        el.style.transform = 'translateY(10px)';
        el.style.transition = 'opacity 0.4s ease-in-out, transform 0.4s ease-in-out';
        
        setTimeout(() => {
            el.style.opacity = '1';
            el.style.transform = 'translateY(0)';
        }, 80 * index);
    });
});